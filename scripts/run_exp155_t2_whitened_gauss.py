"""EXP155 — T2 identifier: exp13-style shrinkage Gaussian on PCA-whitened features, fold 0.

Identifier R[q, g] = log N(z_q | mu_g, diag(var)) on whitened features, where:
  - standardized per-day features D[m][a] (the same features as EXP151/152, one row per glyph per day);
  - PCA whitening (<= 256 components) fit on the pooled fit-day rows;
  - mu_g = mean over fit days of glyph g's whitened row; shared diagonal variance from within-glyph
    residuals, shrunk 10% toward its mean (exp13 SHRINK = 0.1).
This is the exp13 "shrinkage Gaussian encoding likelihood" recipe applied to the T2 feature space.
Deviation from exp13 (disclosed): exp13 used rank-gauss blocks on the S2/S3 champion; here the input
is the EXP151 T2 feature family, so the identifier is a new T2 term, not a replay of exp13.

Protocol: identical to EXP152 (inner LODO on six mouse-day cells, shared alpha in {0, .1, .25, .5}
chosen by mean paired exact gain, outer read only if alpha* > 0, PASS = fold mean >= +0.30 and each
mouse >= -0.15). The harness is reused from scripts/run_exp152_t2_identifiers.py; only the identifier
and the output folder change.

Usage: FOLD=0 python scripts/run_exp155_t2_whitened_gauss.py
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")

import scripts.run_exp152_t2_identifiers as X  # noqa: E402
from siclink.exp121_core.common import RUNS  # noqa: E402

PCA_DIM = 256
SHRINK = 0.1
G = X.G


def whitened_gauss_scores(fit_days, query, pca_dim=PCA_DIM, shrink=SHRINK):
    """fit_days: list of (G, F) standardized arrays (one per fit day); query: (G, F).

    Returns (G, G) log-likelihood matrix: row = query glyph, column = candidate glyph.
    """
    A = len(fit_days)
    Xtr = np.concatenate(fit_days).astype(np.float64)              # (A*G, F)
    y = np.tile(np.arange(G), A)
    mu_all = Xtr.mean(0)
    Xc = Xtr - mu_all
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(pca_dim, vt.shape[0])
    comp_sd = np.maximum(s[:k] / np.sqrt(len(Xc)), 1e-8)
    Pm = vt[:k].T / comp_sd[None, :]                                # whitening map
    Zt = Xc @ Pm                                                    # (A*G, k)
    Zq = (query.astype(np.float64) - mu_all) @ Pm                   # (G, k)
    mu = np.zeros((G, k))
    for d in range(A):
        mu += Zt[d * G:(d + 1) * G]
    mu /= A
    resid = Zt - mu[y]
    var = resid.var(0) + 1e-6
    var = (1.0 - shrink) * var + shrink * float(var.mean())
    iv = 1.0 / var
    z2 = (Zq * Zq) @ iv
    m2 = (mu * mu) @ iv
    cross = Zq @ (mu * iv[None, :]).T
    return (-0.5 * (z2[:, None] + m2[None, :] - 2.0 * cross)).astype(np.float32)


def identifier_scores_W(tech, fit_days, query, ink):
    return whitened_gauss_scores(fit_days, query), None


def main():
    X.OUT_ROOT = RUNS / "exp155_t2_whitened_gauss" / f"f{X.FOLD}"
    X.identifier_scores = identifier_scores_W
    X.run("W")


if __name__ == "__main__":
    main()
