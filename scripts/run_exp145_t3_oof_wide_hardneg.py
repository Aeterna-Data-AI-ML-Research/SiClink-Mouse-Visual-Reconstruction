"""EXP145 — T3 retrain with out-of-fold blend-mined negatives from a wider pool.

Variant (c) of the EXP144 follow-up. Two changes vs EXP144, everything else held fixed:
  1. Cross-fit over repeat holds (3-way). The round-0 net used to mine negatives for hold h
     is trained only on the banks of the OTHER two holds, so its `other` posterior on hold h
     is out-of-fold (EXP144's round-0 net was in-sample on the same episodes).
  2. Wider hard pool: negatives are drawn from top-40 of the deployed blend
     (0.85*log(base)+0.15*log(other)) instead of top-12; one distractor is sampled per query
     per batch from that pool.

Caveat (explicit): holds share the same training targets and the same template reps, so
net_{-h} has seen the target stimuli (but not the trials of hold h as queries). Template-rep
leakage is mild and is documented, not removed.

Anchors, kill rule and evaluation are identical to EXP144: fold mean exact OCF on the
outer held-day queries (rep 3) minus the exp50 'original candidate' anchor must be >= +0.30
on BOTH folds to continue.

Usage: EXP145_SEED_OFFSET=<int> python scripts/run_exp145_t3_oof_wide_hardneg.py <fold>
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
    read_recording, episodes, Retriever, posterior, top,
)
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank  # noqa: E402

SEED_OFFSET = int(os.environ.get("EXP145_SEED_OFFSET", "0"))
OUT = RUNS / ("exp145_t3_oof_wide_hardneg" if SEED_OFFSET == 0
              else f"exp145_t3_oof_wide_hardneg_seed{SEED_OFFSET}")
ANCHOR = {0: 22.153, 1: 22.160}  # exp70 RESULTS.md 'Original candidate' OCF
KILL_MARGIN = 0.30
HOLDS = 3
POOL = 40
BASE_K = 12


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e145] {msg}", flush=True)


def fit_bank_k(bank, ink, rng, K):
    """Same optimiser/schedule as exp69.fit_bank; distractor drawn from a width-K hard pool."""
    net = Retriever(bank[0][0].shape[1])
    params = sum(p.numel() for p in net.parameters())
    assert params >= 300000
    opt = torch.optim.AdamW(net.parameters(), lr=.00045, weight_decay=.02)
    losses = []
    for epoch in range(6):
        total = count = 0
        for e in rng.permutation(len(bank)):
            q, g, missed, hard = bank[e]
            for batch in np.array_split(rng.permutation(len(q)), 10):
                distractors = hard[batch, rng.integers(K, size=len(batch))]
                gallery = np.unique(np.concatenate([batch, distractors]))
                truth = torch.from_numpy(np.searchsorted(gallery, batch))
                logits = net(q[batch], g[gallery], ink[gallery])
                weight = torch.from_numpy((1. + missed[batch]).astype('f'))
                loss = (weight * F.cross_entropy(logits, truth, reduction='none')).sum() / weight.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
                count += len(batch)
        losses.append(total / count)
    print('parameters', params, 'epoch losses', losses, flush=True)
    return net.eval(), losses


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
        train = [x[:, :HOLDS] for x in raw]
        assert train[0].shape[1] == HOLDS
        seed = 690 + f * 2 + int(mouse[-1]) + SEED_OFFSET

        # Episodes per hold (leave-one-repeat-out), materialised once.
        eps = {}
        for h in range(HOLDS):
            source = [np.delete(x, h, axis=1) for x in train]
            queries = [x[:, h:h + 1] for x in train]
            eps[h] = list(episodes(source, queries, kernel))

        # Round-0 base-mined banks per hold (exp69 recipe: top-12 of base).
        base_banks = {}
        for h in range(HOLDS):
            bank = []
            for q, g, base in eps[h]:
                ids_l = np.arange(len(q))
                missed = ~(top(base, 200) == ids_l[:, None]).any(1)
                bank.append((q, g, missed, top(base, BASE_K)))
            base_banks[h] = bank

        # Cross-fit: net_{-h} trained on the other two holds only.
        oof_nets = {}
        for h in range(HOLDS):
            log(f"f{f} {mouse}: round-0 cross-fit net for hold {h} (trained on holds != {h})")
            bank = [b for hh in range(HOLDS) if hh != h for b in base_banks[hh]]
            torch.manual_seed(seed + 10 + h)
            oof_nets[h], _ = fit_bank_k(bank, INK, np.random.default_rng(seed + 20 + h), BASE_K)

        # Round-1 bank: negatives from OOF blend, pool width POOL.
        log(f"f{f} {mouse}: round-1 OOF blend-mined bank (pool top-{POOL})")
        bank1 = []
        for h in range(HOLDS):
            for q, g, base in eps[h]:
                with torch.no_grad():
                    other = posterior(oof_nets[h](q, g, INK).numpy(), 0.36)
                blend = softmax(.85 * np.log(np.maximum(base, 1e-30)) +
                                .15 * np.log(np.maximum(other, 1e-30)), axis=1)
                ids_l = np.arange(len(q))
                missed = ~(top(blend, 200) == ids_l[:, None]).any(1)
                bank1.append((q, g, missed, top(blend, POOL)))

        torch.manual_seed(seed)
        net1, losses = fit_bank_k(bank1, INK, np.random.default_rng(seed + 145), POOL)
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
