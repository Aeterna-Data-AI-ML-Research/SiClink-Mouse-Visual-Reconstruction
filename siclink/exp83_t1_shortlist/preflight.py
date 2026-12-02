"""<2min EXP83 preflight gates."""
from __future__ import annotations

import time

import numpy as np

from siclink.exp83_t1_shortlist.leakage import (
    assert_confirmation_pair_disjoint,
    assert_disjoint_glyph_sets,
    assert_permutation_invariance,
)
from siclink.exp83_t1_shortlist.matching import mutual_best_links, pool_logits_with_links
from siclink.exp83_t1_shortlist.pairwise_lr import (
    fit_pairwise_weights,
    mine_hard_pairs,
    pairwise_llr,
    resolve_shortlist,
    unit_window_features,
)


def synthetic_pairwise_separation(seed: int = 83) -> dict:
    rng = np.random.default_rng(seed)
    D, R = 64, 4
    mu0 = rng.normal(size=D).astype(np.float32)
    mu1 = mu0.copy()
    mu1[:8] += 1.5  # discriminative dims
    # queries for glyph 0 and 1
    q0 = mu0 + rng.normal(0, 0.1, size=(R, D)).astype(np.float32)
    q1 = mu1 + rng.normal(0, 0.1, size=(R, D)).astype(np.float32)
    templates = np.stack([mu0, mu1])
    hard = np.array([[0, 1]], dtype=np.int64)
    w = fit_pairwise_weights(templates, hard)
    # train-like: accumulate loss proxy = -correct LLR
    losses = []
    for step in range(40):
        # reinforce weights on discriminative dims
        grad = np.zeros_like(w)
        for q, true, other in ((q0.mean(0), 0, 1), (q1.mean(0), 1, 0)):
            llr = pairwise_llr(q, templates[true], templates[other], w)
            # want llr > 0
            losses.append(max(0.0, 1.0 - llr))
            direction = templates[true] - templates[other]
            grad += np.abs(direction) * np.sign(max(0.0, 1.0 - llr))
        w = np.maximum(w + 0.05 * grad / (grad.sum() + 1e-8), 0)
        w = w / (w.sum() + 1e-8)
    # evaluate top1
    correct = 0
    for q, true in ((q0, 0), (q1, 1)):
        base = np.zeros(2)
        short = np.array([0, 1])
        out = resolve_shortlist(q, templates, short, w, base, w_lr=1.0, mode="pairwise_lr")
        correct += int(out.argmax() == true)
    top1 = correct / 2
    # shuffled collapses
    shuf_correct = 0
    for q, true in ((q0, 0), (q1, 1)):
        base = np.zeros(2)
        out = resolve_shortlist(q, templates, np.array([0, 1]), w, base, w_lr=1.0, mode="shuffled_neuron")
        # many shuffles
        votes = []
        for s in range(20):
            votes.append(
                resolve_shortlist(q, templates, np.array([0, 1]), w, base, w_lr=1.0, mode="shuffled_neuron").argmax()
            )
        shuf_correct += int(np.mean([v == true for v in votes]) > 0.6)
    return {
        "ok": top1 == 1.0 and losses[-1] < losses[0],
        "top1": top1,
        "loss_first": float(losses[0]),
        "loss_last": float(np.mean(losses[-5:])),
        "shuffled_not_perfect": shuf_correct < 2,
    }


def identity_fallback_check() -> dict:
    rng = np.random.default_rng(0)
    G, D, K = 20, 32, 5
    templates = rng.normal(size=(G, D)).astype(np.float32)
    w = np.ones(D, np.float32) / D
    base = rng.normal(size=G).astype(np.float32)
    short = np.arange(K)
    q = rng.normal(size=(4, D)).astype(np.float32)
    out0 = resolve_shortlist(q, templates, short, w, base, w_lr=0.0)
    max_abs = float(np.max(np.abs(out0 - base)))
    # Arm2 p_min=1.0 → no links
    posts = [rng.dirichlet(np.ones(G), size=30).astype(np.float32) for _ in range(4)]
    links = mutual_best_links(posts, p_min=1.0)
    logits = [rng.normal(size=(30, G)).astype(np.float32) for _ in range(4)]
    pooled = pool_logits_with_links(logits, links)
    pool_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(pooled, logits)))
    return {"ok": max_abs < 1e-4 and len(links) == 0 and pool_diff < 1e-4, "w0_max_abs": max_abs, "pmin_links": len(links)}


def leakage_and_perm_tests(gal_a, gal_b, discovery) -> dict:
    assert_confirmation_pair_disjoint(gal_a, gal_b)
    assert_disjoint_glyph_sets(discovery, [gal_a, gal_b])

    def match_fn(posts):
        links = mutual_best_links(posts, p_min=0.0)
        # return argmax assignment proxy per session from pooled
        logits = posts  # already probs
        pooled = pool_logits_with_links(logits, links, strength=0.5)
        return [p.argmax(1) for p in pooled]

    rng = np.random.default_rng(1)
    posts = [rng.dirichlet(np.ones(16), size=12).astype(np.float32) for _ in range(4)]
    inv = assert_permutation_invariance(match_fn, posts, n_trials=3, seed=83)
    return {"ok": True, **inv}


def run_preflight(gal_a, gal_b, discovery) -> dict:
    t0 = time.time()
    synth = synthetic_pairwise_separation()
    ident = identity_fallback_check()
    leak = leakage_and_perm_tests(gal_a, gal_b, discovery)
    out = {
        "seconds": time.time() - t0,
        "synthetic": synth,
        "identity_fallback": ident,
        "leakage_perm": leak,
        "ok": bool(synth["ok"] and ident["ok"] and leak["ok"]),
    }
    assert out["ok"], out
    assert out["seconds"] < 120
    return out
