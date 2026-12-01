"""Decode a balanced posterior under estimated image-to-image OCF utility."""
from functools import lru_cache

import numpy as np
from siclink.paths import find_repo_root


@lru_cache(maxsize=1)
def image_utility():
    with np.load(find_repo_root()/'.cache_tmp/hybrid_exact_ocf_2748.npz') as z:
        matrix=z['S'].astype(np.float32)
    assert matrix.shape==(2748,2748) and np.isfinite(matrix).all()
    np.fill_diagonal(matrix,100)
    return matrix


def posterior(score,temperature):
    # Both offsets preserve the exact optimal permutation, but ease balancing.
    x=score-score.mean(1,keepdims=True)
    x-=x.mean(0)
    scale=max(float(np.median(x.std(1)))*temperature,1e-5)
    kernel=np.exp(np.clip((x-x.max(1,keepdims=True))/scale,-60,0))
    v=np.ones(len(x))
    for _ in range(80):
        u=1/np.maximum(kernel@v,1e-30)
        v=1/np.maximum(kernel.T@u,1e-30)
        v/=v.mean()
    p=kernel*v
    p/=p.sum(1,keepdims=True)
    return p.astype(np.float32)


def decode(score,utility,temperature):
    p=posterior(score,temperature)
    # Each image is scored for its standalone PNG, even when targets form a permutation.
    # Axis 0 of utility is the output image and axis 1 is the unknown true glyph.
    return np.argmax(p.astype(np.float32)@utility.T,axis=1)
