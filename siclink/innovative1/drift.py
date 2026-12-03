"""Full-glyph, source-day drift audit for INN1_C. Execute on the RunPod worker."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve
from scipy.ndimage import gaussian_filter

from siclink.exp28_krr_assign.features import glyph_features
from src.dataloader import load_blocks


BANDS = ((40, 80), (80, 130), (130, 250))
FEATURE_COLUMNS = {
    "coarse_8x8": slice(768, 832),
    "glyph_768d": slice(0, 768),
    "hessian_sigma4": slice(832, 1088),
    "contours_sigma1": slice(256, 512),
    "contours_sigma4": slice(832, 1088),
}
HALVES = ((0, 2), (1, 3))
FEATURE_ALIAS = "contours_sigma4"


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checkpoint_for(path, root):
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for file in sorted(p for p in (root / "train").rglob("*.npz") if not p.name.startswith("._")):
        with file.open("rb") as handle:
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    digest.update((root / "catalog.json").read_bytes())
    fingerprint = digest.hexdigest()
    if path.exists():
        checkpoint = json.loads(path.read_text())
        if checkpoint["fingerprint"] != fingerprint:
            raise ValueError("Checkpoint does not match this script and training dataset")
        return checkpoint
    return {"fingerprint": fingerprint, "completed": {}}


def rich_features(bank):
    """Use the original 768 columns and exp32's two appended blocks."""
    coarse = gaussian_filter(bank, (0, 4, 4))[:, 4::8, 4::8].reshape(len(bank), -1)
    xx, xy, yy = [
        gaussian_filter(bank, (0, 4, 4), order=order)
        for order in ((0, 2, 0), (0, 1, 1), (0, 0, 2))
    ]
    blocks = [glyph_features(bank), coarse]
    for angle in np.arange(4) * np.pi / 4:
        c, s = np.cos(angle), np.sin(angle)
        d = c*c*xx + 2*c*s*xy + s*s*yy
        blocks.append(gaussian_filter(d*d, (0, 6, 6))[:, 4::8, 4::8].reshape(len(bank), -1))
    return np.concatenate(blocks, axis=1)


def response_cube(block, n):
    counts = block.counts(bin_ms=10).reshape(len(block), block.n_units, 25)
    order = np.lexsort((block.sample_ids, block.targets))
    np.testing.assert_array_equal(block.targets[order], np.repeat(np.arange(n), 4))
    bands = [counts[:, :, start // 10:stop // 10].sum(-1) for start, stop in BANDS]
    return np.stack(bands, axis=1)[order].reshape(n, 4, len(BANDS), block.n_units)


def feature_projectors(features, held_sets):
    """Fit each glyph-to-response design on its source glyphs only."""
    n = len(features)
    for held in held_sets:
        train = np.setdiff1d(np.arange(n), held)
        x = features[train].astype(np.float64)
        center = x.mean(0)
        scale = np.maximum(x.std(0), 1e-8)
        x = (x - center) / scale
        count = min(48, len(train) - 1, x.shape[1])
        covariance = x.T @ x
        _, directions = eigh(covariance, subset_by_index=(x.shape[1] - count, x.shape[1] - 1))
        z = x @ directions
        target = ((features[held] - center) / scale) @ directions
        weights = target @ solve(z.T @ z + 0.05 * len(train) * np.eye(count), z.T, assume_a="pos")
        yield train, held, weights


def fitted_responses(features, recordings, held_sets):
    n = len(features)
    source = recordings.reshape(n, -1)
    fit = np.empty_like(source)
    for train, held, weights in feature_projectors(features, held_sets):
        y = source[train]
        center = y.mean(0)
        fit[held] = weights @ (y - center) + center
    return fit.reshape(recordings.shape)


def correlation_statistics(a, b):
    return np.stack([a.sum(1), b.sum(1), (a*a).sum(1), (b*b).sum(1), (a*b).sum(1)], axis=-1)


def pearson(stats, n):
    sx, sy, xx, yy, xy = stats.T
    denominator = np.sqrt(np.maximum((xx - sx*sx/n) * (yy - sy*sy/n), 1e-20))
    return (xy - sx*sy/n) / denominator


def drift(a, b, boot):
    # Remove each unit's across-glyph offset before pooling unit responses.
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    pairs = ((a[:, 0], b[:, 1]), (a[:, 1], b[:, 0]), (a[:, 0], a[:, 1]), (b[:, 0], b[:, 1]))
    unit_count = a.shape[2]
    stats = np.concatenate([correlation_statistics(x, y) for x, y in pairs], axis=1)
    stats = np.vstack((stats.sum(0), boot @ stats)).reshape(-1, 4, 5)
    r = pearson(stats.reshape(-1, 5), len(a)*unit_count).reshape(-1, 4)
    cross = r[:, :2].mean(1)
    reliable = (r[:, 2] > 0) & (r[:, 3] > 0)
    corrected = cross / np.sqrt(np.maximum(r[:, 2] * r[:, 3], 1e-4))
    valid_boot = corrected[1:][reliable[1:]]
    return {
        "r_cross": float(cross[0]),
        "r_split_a": float(r[0, 2]), "r_split_b": float(r[0, 3]),
        "rho_disatt": float(corrected[0]) if reliable[0] else None,
        "ci95": np.quantile(valid_boot, [0.025, 0.975]).tolist() if len(valid_boot) >= 190 else None,
        "valid_bootstrap_draws": len(valid_boot),
    }


def run(root, checkpoint_path):
    images = np.load(root / "train/pictures.npz", allow_pickle=False)["images"]
    features = rich_features((images >= 128).astype("f"))
    n = len(images)
    assert features.shape == (n, 1088)
    rng = np.random.default_rng(1003)
    held_sets = np.array_split(rng.permutation(n), min(5, n))
    boot = rng.multinomial(n, np.full(n, 1/n), size=200).astype("f")
    by_mouse = {}
    for block in load_blocks(root, "train"):
        counts = response_cube(block, n)
        halves = np.stack([counts[:, half].mean(1) for half in HALVES], axis=1)
        by_mouse.setdefault(block.mouse, {})[block.session] = halves
    checkpoint = checkpoint_for(checkpoint_path, root)
    complete = checkpoint["completed"]
    for mouse, days in sorted(by_mouse.items()):
        sessions = sorted(days)
        recordings = np.stack([days[s] for s in sessions], axis=1)
        for name, columns in FEATURE_COLUMNS.items():
            # The requested Hessian and sigma-4 feature blocks are aliases in rich_features.
            if name == FEATURE_ALIAS:
                continue
            key = f"{mouse}/{name}"
            if key in complete:
                assert len(complete[key]) == 18
                print(f"Resumed {key}", flush=True)
                continue
            rows = []
            projected = fitted_responses(features[:, columns], recordings, held_sets)
            for i, j in itertools.combinations(range(len(sessions)), 2):
                for k, band in enumerate(BANDS):
                    rows.append({
                        "mouse": mouse, "day_a": sessions[i], "day_b": sessions[j],
                        "feature": name, "latency_ms": list(band), "glyphs": n,
                        **drift(projected[:, i, :, k], projected[:, j, :, k], boot),
                    })
            complete[key] = rows
            write_json(checkpoint_path, checkpoint)
            print(f"Checkpoint {key} ({len(complete)} of 8)", flush=True)
    return n, by_mouse, [row for batch in complete.values() for row in batch]


def main():
    data = Path("data")
    demo_root = data / "demo_dataset"
    demo_block = load_blocks(demo_root, "train")[0]
    demo_counts = demo_block.counts(bin_ms=10)
    demo_images = np.load(demo_root / "train/pictures.npz", allow_pickle=False)["images"]
    assert demo_counts.shape == (len(demo_block), demo_block.n_units * 25)
    assert rich_features((demo_images >= 128).astype("f")).shape == (len(demo_images), 1088)
    out = Path(sys.argv[1])
    checkpoint_path = out.with_name("inn1_c_checkpoint_v2.json")
    n, mice, rows = run(data / "official_dataset", checkpoint_path)
    assert n == 2748 and len(mice) == 2 and all(len(days) == 4 for days in mice.values())
    assert len(rows) == 144
    summaries = []
    for mouse in mice:
        for band in BANDS:
            means = {}
            for feature in FEATURE_COLUMNS:
                if feature == FEATURE_ALIAS:
                    continue
                values = [r["rho_disatt"] for r in rows
                          if r["mouse"] == mouse and r["feature"] == feature and tuple(r["latency_ms"]) == band]
                assert len(values) == 6
                if all(v is not None for v in values):
                    means[feature] = float(np.mean(values))
            ratio = max(means.values()) / min(means.values()) if len(means) > 1 and min(means.values()) > 0 else None
            summaries.append({"mouse": mouse, "latency_ms": band, "mean_by_feature": means, "max_min_ratio": ratio})
    write_json(out, {
        "experiment": "INN1_C", "ALLOW_KAGGLE_SUBMIT": False,
        "glyphs_per_day_per_mouse": n, "bootstrap_draws": 200, "seed": 1003,
        "feature_aliases": {"contours_sigma4": "hessian_sigma4"},
        "repeat_halves_zero_based": HALVES, "rows": rows, "summaries": summaries,
        "reweight_trigger": any(r["max_min_ratio"] is not None and r["max_min_ratio"] >= 1.25 for r in summaries),
    })


if __name__ == "__main__":
    main()
