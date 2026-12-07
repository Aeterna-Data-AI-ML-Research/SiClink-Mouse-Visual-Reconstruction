"""EXP153 — T3 retriever trained listwise over each query's own top-200 shortlist.

Changes vs EXP145 (everything else held fixed, incl. cross-fit round-0 nets and evaluation):
  Round-1 loss. For each query, the candidate set is its own top-200 of the OOF blend
  (0.85*log base + 0.15*log other), not the batch plus one sampled distractor from top-40.
  Within each batch the softmax is masked to each row's shortlist; the true glyph is always
  kept as a candidate (so queries whose truth falls outside top-200 are still trained, with
  the exp69 weight of 2 for "missed" queries).

Scope: mice1, fold 0 only (the locked gate). Gate: the mice1 fold-0 exact OCF of the blend
must beat the shipped T3 mice1 fold-0 score (exp70 reranker, 24.38) by >= +0.50.

ALLOW_KAGGLE_SUBMIT=False. Artifacts -> runs/exp153_t3_shortlist_listwise/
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
from scripts.run_exp145_t3_oof_wide_hardneg import fit_bank_k  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank  # noqa: E402

OUT = RUNS / "exp153_t3_shortlist_listwise"
SHIPPED_MICE1_F0 = 24.38  # runs/exp70_union_reranker/f0_mice1.npz 'score' mean
GATE_MARGIN = 0.50
HOLDS = 3
SHORTLIST = 200
BASE_K = 12


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e153] {msg}", flush=True)


def fit_listwise(bank, ink, rng):
    """Masked softmax over each query's own shortlist; truth always a candidate."""
    net = Retriever(bank[0][0].shape[1])
    params = sum(p.numel() for p in net.parameters())
    assert params >= 300000, params
    opt = torch.optim.AdamW(net.parameters(), lr=.00045, weight_decay=.02)
    losses = []
    for epoch in range(6):
        total = count = 0
        for e in rng.permutation(len(bank)):
            q, g, missed, S = bank[e]
            for batch in np.array_split(rng.permutation(len(q)), 10):
                B = len(batch)
                gallery = np.unique(np.concatenate([batch, S[batch].ravel()]))
                G = len(gallery)
                allowed = np.zeros((B, G), dtype=bool)
                allowed[np.arange(B)[:, None], np.searchsorted(gallery, S[batch])] = True
                tpos = np.searchsorted(gallery, batch)
                allowed[np.arange(B), tpos] = True
                logits = net(q[batch], g[gallery], ink[gallery])
                logits = logits.masked_fill(~torch.from_numpy(allowed), -1e9)
                weight = torch.from_numpy((1. + missed[batch]).astype('f'))
                truth = torch.from_numpy(tpos)
                loss = (weight * F.cross_entropy(logits, truth, reduction='none')).sum() / weight.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * B
                count += B
        losses.append(total / count)
        log(f"  listwise epoch {epoch} loss {losses[-1]:.4f}")
    print('parameters', params, 'epoch losses', losses, flush=True)
    return net.eval(), losses


def main(f=0):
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
    OUT.mkdir(parents=True, exist_ok=True)
    memo.path = OUT / f"pairs_f{f}.npz"

    mouse = "mice1"
    raw = [read_recording(root, next(e for e in blocks if e["split"] == "train" and
           (e["mouse"], e["session"]) == (mouse, s)))[0][ids] for s in sp.train_sessions]
    train = [x[:, :HOLDS] for x in raw]
    seed = 690 + f * 2 + int(mouse[-1])

    eps = {}
    for h in range(HOLDS):
        source = [np.delete(x, h, axis=1) for x in train]
        queries = [x[:, h:h + 1] for x in train]
        eps[h] = list(episodes(source, queries, kernel))

    # Round-0 (identical to EXP145): base top-12 hard negatives, cross-fit nets per hold.
    base_banks = {}
    for h in range(HOLDS):
        bank = []
        for q, g, base in eps[h]:
            ids_l = np.arange(len(q))
            missed = ~(top(base, 200) == ids_l[:, None]).any(1)
            bank.append((q, g, missed, top(base, BASE_K)))
        base_banks[h] = bank
    oof_nets = {}
    for h in range(HOLDS):
        log(f"round-0 cross-fit net for hold {h}")
        bank = [b for hh in range(HOLDS) if hh != h for b in base_banks[hh]]
        torch.manual_seed(seed + 10 + h)
        oof_nets[h], _ = fit_bank_k(bank, INK, np.random.default_rng(seed + 20 + h), BASE_K)

    # Round-1 (EXP153 change): per-query top-200 shortlist of the OOF blend, listwise loss.
    log("round-1 OOF blend shortlist bank (top-200, listwise)")
    bank1 = []
    for h in range(HOLDS):
        for q, g, base in eps[h]:
            with torch.no_grad():
                other = posterior(oof_nets[h](q, g, INK).numpy(), 0.36)
            blend = softmax(.85 * np.log(np.maximum(base, 1e-30)) +
                            .15 * np.log(np.maximum(other, 1e-30)), axis=1)
            ids_l = np.arange(len(q))
            missed = ~(top(blend, SHORTLIST) == ids_l[:, None]).any(1)
            bank1.append((q, g, missed, top(blend, SHORTLIST)))
    torch.manual_seed(seed)
    net1, losses = fit_listwise(bank1, INK, np.random.default_rng(seed + 153))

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
    ocf = float(scores.mean())
    delta = ocf - SHIPPED_MICE1_F0
    verdict = "PASS" if delta >= GATE_MARGIN else "KILL"
    result = {
        "experiment": "EXP153_T3_SHORTLIST_LISTWISE",
        "ALLOW_KAGGLE_SUBMIT": False,
        "fold": f, "mouse": mouse,
        "shortlist": SHORTLIST, "base_K": BASE_K, "holds": HOLDS,
        "ocf_mean": ocf,
        "shipped_mice1_f0": SHIPPED_MICE1_F0,
        "delta_vs_shipped": delta,
        "gate_margin": GATE_MARGIN,
        "top1_pct": float((pred == truth).mean() * 100),
        "losses_round1": losses,
        "verdict": verdict,
        "wall_s": time.time() - t0,
    }
    np.savez_compressed(OUT / f"f{f}_{mouse}.npz", pred=pred, truth=truth, scores=scores)
    (OUT / f"f{f}_{mouse}.json").write_text(json.dumps(result, indent=2, default=float))
    log(json.dumps(result, default=float))
    return result


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
