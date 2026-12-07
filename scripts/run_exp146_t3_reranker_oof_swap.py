"""EXP146 — does the EXP145 out-of-fold posterior improve the SHIPPED exp70 union reranker?

Pre-run consult (Sol medium, .cache_tmp/exp146_consult/answer_prerun.md) recommended a cheap
diagnostic before any two-fold spend. Arms per mouse, fold f:
  S  shipped exp70 reranker (other = exp69 net posterior). Must reproduce runs/exp70_union_reranker
     pred EXACTLY (preflight assertion).
  B  85/15 blend control (exp70 'blendscore').
  A  FULL SWAP: EXP145 net1 posterior replaces `other` in union construction, ranker features and
     the blend. Ranker weights are exp70's (trained on exp69 `other`), frozen.
  D  DIAGNOSTIC: shipped union (ix) and shipped blend mass fixed; only the ranker's
     `other`-derived feature VALUES come from the EXP145 posterior. Separates ranking-inside-union
     gains from union-membership / blend-mass changes.

Gate (unchanged from EXP146 plan): continue only if A beats S by >= +0.30 on BOTH folds.
Usage: python scripts/run_exp146_t3_reranker_oof_swap.py <fold> [mice1,mice2]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.exp69_contrastive_retrieval import (  # noqa: E402
    RUNS, load_paths, make_fold_splits, prepare_stimuli, corrected_utility,
    read_recording, episodes, train_model, posterior, top, ExactPairOCFMemo,
)
from scripts.exp70_union_reranker import ranker, design, rescore, normalized  # noqa: E402
from scripts.run_exp145_t3_oof_wide_hardneg import fit_bank_k, HOLDS, POOL, BASE_K  # noqa: E402
from siclink.ocf_bank import eval_ocf_closed_bank  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

OUT = RUNS / "exp146_reranker_oof_swap"
KILL_MARGIN = 0.30


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e146] {msg}", flush=True)


def exp145_net1(train, kernel, ink, seed):
    """Exact replica of run_exp145 mouse-level posterior: 3-way cross-fit + final net."""
    eps = {}
    for h in range(HOLDS):
        source = [np.delete(x, h, axis=1) for x in train]
        queries = [x[:, h:h + 1] for x in train]
        eps[h] = list(episodes(source, queries, kernel))
    base_banks = {}
    for h in range(HOLDS):
        bank = []
        for q, g, base in eps[h]:
            ids_l = np.arange(len(q))
            missed = ~(top(base, 200) == ids_l[:, None]).any(1)
            bank.append((q, g, missed, top(base, BASE_K)))
        base_banks[h] = bank
    oof = {}
    for h in range(HOLDS):
        bank = [b for hh in range(HOLDS) if hh != h for b in base_banks[hh]]
        torch.manual_seed(seed + 10 + h)
        oof[h], _ = fit_bank_k(bank, ink, np.random.default_rng(seed + 20 + h), BASE_K)
    bank1 = []
    for h in range(HOLDS):
        for q, g, base in eps[h]:
            with torch.no_grad():
                other = posterior(oof[h](q, g, ink).numpy(), .36)
            blend = softmax(.85 * np.log(np.maximum(base, 1e-30)) +
                            .15 * np.log(np.maximum(other, 1e-30)), axis=1)
            ids_l = np.arange(len(q))
            missed = ~(top(blend, 200) == ids_l[:, None]).any(1)
            bank1.append((q, g, missed, top(blend, POOL)))
    torch.manual_seed(seed)
    net1, losses = fit_bank_k(bank1, ink, np.random.default_rng(seed + 145), POOL)
    return net1, losses


def design_fixed(base, other, ix, q, g):
    """Mirror of exp70.design feature columns, but at a FIXED union `ix`."""
    rows = np.arange(len(base))[:, None]
    a, b = [np.log(np.maximum(p[rows, ix], 1e-30)) for p in (base, other)]

    def log_rank(p):
        return np.log1p(np.argsort(np.argsort(-p, axis=1), axis=1)[rows, ix])
    cosine = (normalized(q) @ normalized(g).T)[rows, ix]
    agreement = np.sqrt(base * other).sum(1, keepdims=True)
    gap = b - a
    return np.stack([a, b, log_rank(base), log_rank(other), gap ** 2, cosine,
                     gap * agreement, gap * np.log(base.max(1, keepdims=True)),
                     gap * np.log(other.max(1, keepdims=True))], axis=-1)


def rerank_fixed(model, base, other_blend, ix, valid, x):
    """exp70.rescore math with union, blend and feature matrix supplied explicitly."""
    blend = softmax(.85 * np.log(np.maximum(base, 1e-30)) +
                    .15 * np.log(np.maximum(other_blend, 1e-30)), axis=1)
    rows, cols = np.nonzero(valid)
    logit = np.full(ix.shape, -np.inf)
    logit[valid] = model.decision_function(x[valid])
    original = blend[rows, ix[rows, cols]]
    mass = np.where(valid, blend[np.arange(len(ix))[:, None], ix], 0).sum(1)
    probs = softmax(logit, axis=1)[valid] * mass[rows]
    revised = blend.copy()
    revised[rows, ix[rows, cols]] = .5 * original + .5 * probs
    np.testing.assert_allclose(revised.sum(1), 1, atol=2e-6)
    return revised


def main(f, mice):
    t0 = time.time()
    torch.set_num_threads(4)
    root = load_paths().official
    img = np.load(root / 'train/pictures.npz')['images']
    pix = ((img >= 128) * 255).astype('B')
    sp = make_fold_splits(img, seed=0)[f]
    ids = sp.seen_targets
    n = len(ids)
    assert (len(sp.unseen_targets), n, 3 * n) == (340, 2408, 7224)
    ink = pix[ids].reshape(n, 16, 4, 16, 4).mean((2, 4)).reshape(n, -1).astype('f')
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
    ink = torch.from_numpy(ink * 16)
    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    u = np.load(RUNS / 'exp40_expected_utility' / f'utility_f{f}.npy', mmap_mode='r')
    with np.load(RUNS / 'exp43_matrix_completion' / f'correction_f{f}.npz') as z:
        utility = corrected_utility(u, dict(z))
    blocks = json.loads((root / 'catalog.json').read_text())['blocks']
    memo = ExactPairOCFMemo(RUNS / 'exp70_union_reranker' / f'pairs_f{f}.npz')
    memo.path = OUT / f'pairs_f{f}.npz'
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for mouse in mice:
        raw = [read_recording(root, next(e for e in blocks if e['split'] == 'train' and
               (e['mouse'], e['session']) == (mouse, s)))[0][ids] for s in sp.train_sessions]
        train = [x[:, :3] for x in raw]
        seed = 690 + f * 2 + int(mouse[-1])
        log(f"f{f} {mouse}: shipped ranker + exp69 net")
        model = ranker(train, kernel, ink, seed + 1000)
        net69, _ = train_model(train, kernel, ink, seed)
        log(f"f{f} {mouse}: EXP145 OOF net1")
        net145, losses145 = exp145_net1(train, kernel, ink, seed)

        arms = {k: [] for k in ('S', 'B', 'A', 'D')}
        truth_ids = []
        for q, g, base in episodes(train, [x[:, 3:4] for x in raw], kernel):
            with torch.no_grad():
                o69 = posterior(net69(q, g, ink).numpy(), .36)
                o145 = posterior(net145(q, g, ink).numpy(), .36)
            qn, gn = q.numpy(), g.numpy()
            # S: shipped
            revS, blendS = rescore(model, base, o69, qn, gn)
            arms['S'].append(ids[np.argmax(revS @ utility.T, axis=1)])
            arms['B'].append(ids[np.argmax(blendS @ utility.T, axis=1)])
            # A: full swap
            revA, _ = rescore(model, base, o145, qn, gn)
            arms['A'].append(ids[np.argmax(revA @ utility.T, axis=1)])
            # D: shipped union + blend fixed, only ranker feature values from EXP145
            ix69, valid69, _ = design(base, o69, qn, gn)
            xD = design_fixed(base, o145, ix69, qn, gn)
            revD = rerank_fixed(model, base, o69, ix69, valid69, xD)
            arms['D'].append(ids[np.argmax(revD @ utility.T, axis=1)])

        pred = {k: np.concatenate(v) for k, v in arms.items()}
        # Preflight: S must reproduce the shipped exp70 predictions exactly.
        with np.load(RUNS / 'exp70_union_reranker' / f'f{f}_{mouse}.npz') as z:
            shipped_pred, shipped_score, blend_score = z['pred'], z['score'], z['blendscore']
            truth = z['truth']
        np.testing.assert_array_equal(truth, np.tile(ids, 3))
        mismatch = int((pred['S'] != shipped_pred).sum())
        log(f"f{f} {mouse}: preflight S vs shipped pred mismatches = {mismatch} (must be 0)")
        if mismatch:
            raise SystemExit(f"preflight failed: {mismatch} mismatched predictions")

        scores = {'S': shipped_score, 'B': blend_score}
        for k in ('A', 'D'):
            scores[k] = eval_ocf_closed_bank(pred[k], truth, pix, memo, n_workers=6)
            assert len(scores[k]) == 7224
        result[mouse] = dict(
            ocf={k: float(v.mean()) for k, v in scores.items()},
            exp145_losses=losses145,
            delta_A_vs_S=float((scores['A'] - scores['S']).mean()),
            delta_D_vs_S=float((scores['D'] - scores['S']).mean()),
        )
        log(f"f{f} {mouse}: OCF S={result[mouse]['ocf']['S']:.3f} B={result[mouse]['ocf']['B']:.3f} "
            f"A={result[mouse]['ocf']['A']:.3f} D={result[mouse]['ocf']['D']:.3f}")
        np.savez_compressed(OUT / f'f{f}_{mouse}.npz', truth=truth, **{f'pred_{k}': v for k, v in pred.items()},
                            **{f'score_{k}': v for k, v in scores.items()})

    result['wall_s'] = time.time() - t0
    (OUT / f'f{f}_{"-".join(mice)}.json').write_text(json.dumps(result, indent=2, default=float))
    log(json.dumps(result, default=float))


if __name__ == '__main__':
    fold = int(sys.argv[1])
    mice = tuple(sys.argv[2].split(',')) if len(sys.argv) > 2 else ('mice1', 'mice2')
    main(fold, mice)
