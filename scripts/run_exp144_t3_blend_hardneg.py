"""EXP144 — T3 primary retrain with blend-mined hard negatives (single hypothesis).

Hypothesis: the exp69 retriever is trained with negatives mined from its own base decoder
only (top-12 of base). Re-mining negatives from the decoder that is actually deployed,
the 0.85*log(base) + 0.15*log(other) blend, should sharpen the within-union ranking that
dominates the T3 gap (see .cache_tmp/ds_audit/oracle_t3_union_f*.json). Everything else
(architecture, 6 epochs, AdamW, decoder, utility) is held fixed.

Design notes / limits (explicit):
  * Round 0 net is trained by exp69.train_model; its `other` on the training episodes is
    in-sample (the same episodes it was trained on), so round-1 negatives come from a
    training-fit decoder, not an out-of-fold one. This is a known bias.
  * Evaluation uses only the outer held-day queries (rep 3) and exact PNG-parity OCF.
  * Comparison anchor = exp50 'original candidate' decode (f0 22.153, f1 22.160 mean OCF),
    NOT the exp70 reranker. Primary-only must beat the anchor by >= +0.30 on BOTH folds
    to continue; otherwise KILL.

Usage: python scripts/run_exp144_t3_blend_hardneg.py <fold>
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.exp69_contrastive_retrieval import (  # noqa: E402
    RUNS, load_paths, make_fold_splits, prepare_stimuli, corrected_utility,
    read_recording, episodes, train_model, fit_bank, posterior, top, Retriever,
)
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank  # noqa: E402
from siclink.exp28_krr_assign.baseline import load_block  # noqa: E402,F401
from scripts.exp66_visual_retrieval import neural_features  # noqa: E402
from scripts.exp63_task3_retrieval import paired_sample_bootstrap_z  # noqa: E402

SEED_OFFSET = int(os.environ.get("EXP144_SEED_OFFSET", "0"))
OUT = RUNS / ("exp144_t3_blend_hardneg" if SEED_OFFSET == 0
              else f"exp144_t3_blend_hardneg_seed{SEED_OFFSET}")
ANCHOR = {0: 22.153, 1: 22.160}  # exp70 RESULTS.md 'Original candidate' OCF
KILL_MARGIN = 0.30


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e144] {msg}", flush=True)


def build_bank_blend(train, kernel, net0, rng_seed):
    """Round-1 bank: shortlist = top200 of blend; hard = top12 of blend (deployed decoder)."""
    bank = []
    for hold in range(train[0].shape[1]):
        source = [np.delete(x, hold, axis=1) for x in train]
        queries = [x[:, hold:hold + 1] for x in train]
        for q, g, base in episodes(source, queries, kernel):
            with torch.no_grad():
                other = posterior(net0(q, g, INK).numpy(), 0.36)
            blend = softmax(.85 * np.log(np.maximum(base, 1e-30)) + .15 * np.log(np.maximum(other, 1e-30)), axis=1)
            ids = np.arange(len(q))
            missed = ~(top(blend, 200) == ids[:, None]).any(1)
            hard = top(blend, 12)
            bank.append((q, g, missed, hard))
    return bank


def main(f):
    global INK
    t0 = time.time()
    torch.set_num_threads(4)
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    sp = make_fold_splits(img, seed=0)[f]
    ids = sp.seen_targets
    n = len(ids)
    assert (len(sp.unseen_targets), n, 3 * n) == (340, 2408, 7224)
    ink = pix[ids].reshape(n, 16, 4, 16, 4).mean((2, 4)).reshape(n, -1).astype("f")
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
    INK = torch.from_numpy(ink * 16)
    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    u = np.load(RUNS / "exp40_expected_utility" / f"utility_f{f}.npy", mmap_mode="r")
    with np.load(RUNS / "exp43_matrix_completion" / f"correction_f{f}.npz") as z:
        utility = corrected_utility(u, dict(z))
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    memo = ExactPairOCFMemo(RUNS / "exp69_contrastive_retrieval" / f"pairs_f{f}.npz")
    memo.path = OUT / f"pairs_f{f}.npz"
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for mouse in ("mice1", "mice2"):
        raw = [read_recording(root, next(e for e in blocks if e["split"] == "train" and
               (e["mouse"], e["session"]) == (mouse, s)))[0][ids] for s in sp.train_sessions]
        train = [x[:, :3] for x in raw]
        seed = 690 + f * 2 + int(mouse[-1]) + SEED_OFFSET
        log(f"f{f} {mouse}: round-0 net")
        net0, _ = train_model(train, kernel, INK, seed)
        log(f"f{f} {mouse}: round-1 blend-mined bank")
        bank = build_bank_blend(train, kernel, net0, seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed + 144)
        net1, losses = fit_bank(bank, INK, rng)
        log(f"f{f} {mouse}: round-1 losses {losses}")
        records = []
        for q, g, base in episodes(train, [x[:, 3:4] for x in raw], kernel):
            with torch.no_grad():
                other = posterior(net1(q, g, INK).numpy(), 0.36)
            mixed = softmax(.85 * np.log(np.maximum(base, 1e-30)) +
                            .15 * np.log(np.maximum(other, 1e-30)), axis=1)
            records.append(ids[np.argmax(mixed @ utility.T, axis=1)])
        pred = np.concatenate(records)
        with np.load(RUNS / "exp50_reliable_time" / f"t3_0.35_f{f}_{mouse}.npz") as z:
            truth = z["truth"]
        np.testing.assert_array_equal(truth, np.tile(ids, 3))
        scores = eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=6)
        assert len(scores) == 7224
        result[mouse] = dict(ocf_mean=float(scores.mean()), losses=losses,
                             top1_pct=float((pred == truth).mean() * 100))
        log(f"f{f} {mouse}: OCF={scores.mean():.3f} top1={result[mouse]['top1_pct']:.2f}")
        np.savez_compressed(OUT / f"f{f}_{mouse}.npz", pred=pred, truth=truth, scores=scores)
    m = (result["mice1"]["ocf_mean"] + result["mice2"]["ocf_mean"]) / 2
    result["fold_mean_ocf"] = m
    result["anchor_ocf"] = ANCHOR[f]
    result["delta_vs_anchor"] = m - ANCHOR[f]
    result["verdict_fold"] = "CONTINUE" if m - ANCHOR[f] >= KILL_MARGIN else "KILL"
    result["seed_offset"] = SEED_OFFSET
    result["wall_s"] = time.time() - t0
    (OUT / f"f{f}.json").write_text(json.dumps(result, indent=2, default=float))
    log(json.dumps(result, default=float))


if __name__ == "__main__":
    main(int(sys.argv[1]))
