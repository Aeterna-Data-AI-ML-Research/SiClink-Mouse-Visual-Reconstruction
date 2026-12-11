"""Train a Task 3 joint reranker with within-query exact OCF preferences."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts import run_t3_joint_ocf_gain as gain
from siclink.ocf_bank import ExactPairOCFMemo
from siclink.paths import ALLOW_KAGGLE_SUBMIT

joint = gain.joint
stroke = gain.stroke
rf = gain.rf
OUT = stroke.RUNS / "t3_joint_ocf_pairwise"
CACHE = gain.CACHE.parent / "t3_joint_ocf_pairwise"
SEED = 22803
EPOCHS = 12
PAIR_SCALE = 5.0


def make_pairs(rows, scores):
    """Index pairs within a query, with an implicit zero-score exp70 action."""
    groups = np.split(np.arange(len(rows)), np.flatnonzero(np.diff(rows)) + 1)
    better, worse, weights = [], [], []
    for group in groups:
        options = np.append(group, len(rows))
        values = np.append(scores[group], 0.)
        i, j = np.triu_indices(len(options), 1)
        diff = values[i] - values[j]
        decisive = diff != 0
        a, b, delta = options[i[decisive]], options[j[decisive]], diff[decisive]
        better.append(np.where(delta > 0, a, b))
        worse.append(np.where(delta > 0, b, a))
        weights.append(np.minimum(np.abs(delta) / 10, 1))
    return tuple(np.concatenate(parts) for parts in (better, worse, weights))


def pack(fold, mouse, folder):
    rotations = []
    for hold in range(3):
        paths = []
        for day in range(3):
            candidates = joint.CACHE / folder.name / f"r{hold}_s{day}.npz"
            labels = gain.CACHE / folder.name / f"target_r{hold}_s{day}.npz"
            target = folder / f"pairs_r{hold}_s{day}.npz"
            if not target.exists():
                rng = np.random.default_rng(gain.SEED + 1000 * fold + 100 * int(mouse[-1]) + 10 * hold + day)
                with np.load(candidates) as z:
                    rows, _, x = gain.sample_candidates(z, rng, gain.LABEL_ROWS)
                with np.load(labels) as z:
                    np.testing.assert_array_equal(x, z["x"])
                    better, worse, weight = make_pairs(rows, z["gain"])
                joint.gate.checkpoint(target, dict(x=x, better=better, worse=worse,
                                                  weight=weight.astype(np.float32)))
            paths.append((candidates, target))
        rotations.append(paths)
    return rotations


class Ranker(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.register_buffer("mean", x.mean(0))
        self.register_buffer("scale", x.std(0, unbiased=False).clamp_min(.01))
        self.layers = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        normalized = ((x - self.mean) / self.scale).clamp(-8, 8)
        return self.layers(normalized).squeeze(-1)

    @torch.no_grad()
    def predict(self, x):
        return np.concatenate([self(torch.from_numpy(part)).numpy()
                               for part in np.array_split(x, max(1, (len(x) + 65535) // 65536))])


def fit(parts):
    rows, wins, losses, weights = [], [], [], []
    offset = 0
    for _, path in parts:
        with np.load(path) as z:
            x = z["x"]
            better, worse = (z[k] for k in ("better", "worse"))
            wins.append(np.where(better == len(x), -1, better + offset))
            losses.append(np.where(worse == len(x), -1, worse + offset))
            weights.append(z["weight"])
            rows.append(x)
            offset += len(x)
    x = torch.from_numpy(np.concatenate(rows))
    better = torch.from_numpy(np.concatenate(wins))
    worse = torch.from_numpy(np.concatenate(losses))
    weight = torch.from_numpy(np.concatenate(weights))
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = Ranker(x)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=.01)
    expected = -x[:, gain.EXPECTED_GAP]
    history = []
    for _ in range(EPOCHS):
        epoch_loss = 0.
        for batch in torch.randperm(len(better), generator=rng).split(512):
            i, j = better[batch], worse[batch]
            ix = torch.cat((i, j))
            active = ix >= 0
            safe = ix.clamp_min(0)
            residual = model(x[safe]) * active
            score = expected[safe] * active + residual
            a, b = score.chunk(2)
            pair_loss = F.softplus(-(a - b) / PAIR_SCALE)
            loss = (weight[batch] * pair_loss).sum() / weight[batch].sum() + .01 * residual.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(batch)
        history.append(epoch_loss / len(better))
    model.history = history
    model.training_counts = dict(pair_count=len(better))
    return model.eval()


def demo():
    joint.demo()
    better, worse, _ = make_pairs(np.array([4, 4, 6]), np.array([-2., 2., -3.]))
    assert set(zip(better, worse)) == {(1, 0), (3, 0), (1, 3), (3, 2)}
    x = torch.ones((4, 14), dtype=torch.float32)
    np.testing.assert_array_equal(Ranker(x).predict(x.numpy()), np.zeros(4))


def run(fold_number, out, cache, pack_training, fit_model, metadata, memo_seed):
    """Run checkpointed calibration and full-fold scoring for an OCF objective."""
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    folds = (0, 1) if fold_number is None else (fold_number,)
    dest = out / ("REPORT.json" if fold_number is None else f"REPORT_f{fold_number}.json")
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, grid=gain.GRID, **metadata)
    for f in folds:
        ctx = stroke.fold_context(f)
        pixels = ctx["pix"][ctx["ids"]]
        maps = stroke.components(pixels).astype(np.float32)
        design = rf.image_design(pixels)
        memo_path = out / f"pairs_f{f}.npz"
        memo = ExactPairOCFMemo(memo_path if memo_path.exists() else memo_seed / memo_path.name)
        memo.path = memo_path
        fold = report["folds"][str(f)] = {}
        cells = []
        for mouse in stroke.MICE:
            path = out / f"f{f}_{mouse}.npz"
            if path.exists():
                with np.load(path) as z:
                    data = dict(z)
                settings = json.loads(str(data.pop("settings")))
            else:
                folder = cache / path.stem
                folder.mkdir(exist_ok=True, parents=True)
                rotations = pack_training(f, mouse, folder)
                settings = gain.calibrate(ctx, mouse, rotations, folder, memo, fit_model=fit_model)
                model = fit_model([item for rotation in rotations for item in rotation])
                settings.update(training_loss=model.history, **model.training_counts)
                print(f, mouse, "frozen", settings["mix"], settings["threshold"],
                      "training loss", model.history[0], model.history[-1], flush=True)
                raw, train = stroke.mouse_raw(ctx, mouse)
                data = gain.outer(ctx, mouse, raw, train, maps, design, model, settings, memo)
                joint.gate.checkpoint(path, dict(**data, settings=np.asarray(json.dumps(settings))))
            cells.append(data)
            fold[mouse] = dict(settings=settings, **gain.summary([data], metadata["seed"] + f))
            print(f, mouse, "outer", fold[mouse]["vs_exp70"]["exact_ocf"], flush=True)
            stroke.save_json(dest, report)
        fold["pooled"] = gain.summary(cells, metadata["seed"] + f)
        stroke.save_json(dest, report)
    report["promotion_gate_pass"] = len(report["folds"]) == 2 and all(
        a["pooled"]["vs_exp70"]["exact_ocf"]["delta_mean"] >= .30
        and a["pooled"]["vs_exp70"]["exact_ocf"]["z"] >= 2.5 for a in report["folds"].values()
    )
    report["wall_s"] = time.monotonic() - start
    stroke.save_json(dest, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1))
    args = parser.parse_args()
    torch.set_num_threads(4)
    demo()
    metadata = dict(seed=SEED, epochs=EPOCHS, pair_temperature=PAIR_SCALE,
                    protocol="Reuse identical inner query samples and exact PNG OCF labels from the pointwise experiment. Form all non-tied preferences within a query, including the exp70 pick at zero gain. Train a small residual scorer with gain-gap-weighted logistic loss and squared residual regularization. Calibrate the same mix and threshold as pointwise on every held-out inner row with models fitted on the other rotations. Refit on all inner rotations. Preserve the same decoding, shortlist tilt, and full-fold scoring as the pointwise experiment.")
    run(args.fold, OUT, CACHE, pack, fit, metadata, gain.OUT)


if __name__ == "__main__":
    main()
