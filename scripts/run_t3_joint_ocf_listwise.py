"""Train the joint Task 3 residual scorer with exact OCF listwise targets."""
import argparse

import numpy as np
import torch
from torch.nn import functional as F

from scripts import run_t3_joint_ocf_pairwise as pairwise

gain = pairwise.gain
joint = gain.joint
OUT = pairwise.stroke.RUNS / "t3_joint_ocf_listwise"
CACHE = gain.CACHE.parent / "t3_joint_ocf_listwise"
TEMPERATURE = pairwise.PAIR_SCALE
BATCH = 32


def make_lists(rows, scores):
    """Pack each query's sampled alternatives beside the exp70 action at zero."""
    groups = np.split(np.arange(len(rows)), np.flatnonzero(np.diff(rows)) + 1)
    shape = (len(groups), 1 + max(map(len, groups)))
    index = np.full(shape, -1, dtype=np.int32)
    exact_gain = np.zeros(shape, dtype=np.float32)
    for i, group in enumerate(groups):
        index[i, 1:len(group) + 1] = group
        exact_gain[i, 1:len(group) + 1] = scores[group]
    return index, exact_gain


def pack(fold, mouse, folder):
    rotations = []
    for hold in range(3):
        paths = []
        for day in range(3):
            candidates = joint.CACHE / folder.name / f"r{hold}_s{day}.npz"
            labels = gain.CACHE / folder.name / f"target_r{hold}_s{day}.npz"
            target = folder / f"lists_r{hold}_s{day}.npz"
            if not target.exists():
                rng = np.random.default_rng(gain.SEED + 1000 * fold + 100 * int(mouse[-1]) + 10 * hold + day)
                with np.load(candidates) as z:
                    rows, _, x = gain.sample_candidates(z, rng, gain.LABEL_ROWS)
                with np.load(labels) as z:
                    np.testing.assert_array_equal(x, z["x"])
                    index, exact_gain = make_lists(rows, z["gain"])
                joint.gate.checkpoint(target, dict(x=x, index=index, exact_gain=exact_gain))
            paths.append((candidates, target))
        rotations.append(paths)
    return rotations


def distribution(values, valid):
    return (values / TEMPERATURE).masked_fill(~valid, -torch.inf).softmax(1)


def fit(parts):
    rows, lists, targets, offset = [], [], [], 0
    for _, path in parts:
        with np.load(path) as z:
            x, index = z["x"], z["index"]
            rows.append(x)
            lists.append(np.where(index >= 0, index + offset, -1))
            targets.append(z["exact_gain"])
            offset += len(x)
    width = max(index.shape[1] for index in lists)
    index = torch.from_numpy(np.concatenate([np.pad(a, ((0, 0), (0, width - a.shape[1])),
                                                    constant_values=-1) for a in lists]))
    exact_gain = torch.from_numpy(np.concatenate([np.pad(a, ((0, 0), (0, width - a.shape[1])))
                                                  for a in targets]))
    x = torch.from_numpy(np.concatenate(rows))
    alternatives = index >= 0
    valid = alternatives.clone()
    valid[:, 0] = True
    target = distribution(exact_gain, valid)
    torch.manual_seed(pairwise.SEED)
    rng = torch.Generator().manual_seed(pairwise.SEED)
    model = pairwise.Ranker(x)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=.01)
    expected = -x[:, gain.EXPECTED_GAP]
    history = []
    for _ in range(pairwise.EPOCHS):
        epoch_loss = 0.
        for batch in torch.randperm(len(index), generator=rng).split(BATCH):
            active = alternatives[batch]
            safe = index[batch].clamp_min(0)
            eligible = valid[batch]
            residual = model(x[safe]) * active
            score = expected[safe] * active + residual
            logits = (score / TEMPERATURE).masked_fill(~eligible, -torch.inf)
            log_prob = F.log_softmax(logits, dim=1).masked_fill(~eligible, 0)
            loss = -(target[batch] * log_prob).sum(1).mean() + .01 * residual[active].square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(batch)
        history.append(epoch_loss / len(index))
    model.history = history
    model.training_counts = dict(query_lists=len(index), labeled_alternatives=len(x))
    return model.eval()


def demo():
    pairwise.demo()
    index, scores = make_lists(np.array([4, 4, 6]), np.array([-2., 2., -3.]))
    np.testing.assert_array_equal(index, [[-1, 0, 1], [-1, 2, -1]])
    valid = torch.from_numpy(index >= 0)
    valid[:, 0] = True
    p = distribution(torch.from_numpy(scores), valid)
    np.testing.assert_allclose(p.sum(1).numpy(), 1, atol=1e-6)
    assert p[0, 2] > p[0, 0] > p[0, 1] and p[1, 0] > p[1, 1] > p[1, 2] == 0
    x = torch.ones((6, 14), dtype=torch.float32)
    assert pairwise.Ranker(x)(x.reshape(2, 3, 14)).shape == (2, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1))
    args = parser.parse_args()
    torch.set_num_threads(4)
    demo()
    metadata = dict(seed=pairwise.SEED, epochs=pairwise.EPOCHS, list_temperature=TEMPERATURE,
                    protocol="Reuse exact PNG OCF labels and sampled inner queries from the pointwise and pairwise experiments, including the zero-gain exp70 action in every training list. Train the same residual network as pairwise by cross-entropy against a softmax of the list's exact OCF gains. Keep the expected exp70 OCF offset, regularization, and validation protocol. Calibrate with exact OCF on every inner query using models fit on the other rotations. Refit on all inner rotations and run frozen outer comparisons against exp70 and the glyph-correctness joint reranker.")
    pairwise.run(args.fold, OUT, CACHE, pack, fit, metadata, pairwise.OUT)


if __name__ == "__main__":
    main()
