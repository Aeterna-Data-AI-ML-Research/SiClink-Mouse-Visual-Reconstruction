"""Tune grayscale variations of exp70's own MBR image on inner repeats."""
import argparse
import json
import time
from multiprocessing import get_context

import numpy as np
from scipy.ndimage import maximum_filter

from scripts import run_t3_joint_reranker as joint
from siclink.metrics import eval_ocf_uint8, float_to_uint8_png_pixels
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

stroke = joint.stroke
OUT = stroke.RUNS / "t3_grayscale_exp70"
CACHE = joint.CACHE.parent / "t3_grayscale_exp70"
SEED = 23503
TOP = 24
QUANTILES = (.20, .40)
ARMS = ("soften_strokes", "nearby_strokes")
GRID = [(arm, quantile) for arm in ARMS for quantile in QUANTILES]
BLOCK = 192
PRUNE_MARGIN = .25


def bank_for(pixels):
    crisp = (pixels >= 128).astype(np.float32)
    return crisp, maximum_filter(crisp, size=(1, 3, 3), mode="constant")


def consensus(probs, crisp):
    k = min(TOP, probs.shape[1])
    first = probs.shape[1] - k
    top = np.argpartition(probs, first, axis=1)[:, -k:]
    weights = np.take_along_axis(probs, top, 1)
    weights = weights / weights.sum(1, keepdims=True)
    return np.einsum("rk,rkhw->rhw", weights, crisp[top])


def render(probs, baseline, bank, arm):
    crisp, near = bank
    anchor = crisp[baseline]
    support = consensus(probs, crisp)
    if arm == "soften_strokes":
        gray = anchor * (.72 + .28 * np.clip(support / .55, 0, 1))
    else:
        halo = .55 * np.clip((support - .15) / .50, 0, 1)
        gray = np.maximum(anchor, halo * near[baseline])
    return float_to_uint8_png_pixels(gray)


def score_batch(job):
    return eval_ocf_uint8(*job, device="cpu", batch_size=8).astype(np.float32)


def score_variant(ship, baseline, truth, old, eligible, bank, arm, folder, stem, pool):
    score = old.copy()
    rows = np.flatnonzero(eligible)
    changed = np.zeros(len(old), dtype=bool)
    for start in range(0, len(rows), BLOCK):
        part = rows[start:start + BLOCK]
        checkpoint = folder / f"{stem}_{arm}_{start}.npz"
        if checkpoint.exists():
            with np.load(checkpoint) as z:
                np.testing.assert_array_equal(part, z["rows"])
                score[part], changed[part] = z["score"], z["changed"]
            continue
        gray = render(ship[part], baseline[part], bank, arm)
        crisp = bank[0][baseline[part]]
        edit = np.any(gray != (255 * crisp).astype(np.uint8), axis=(1, 2))
        sub = part[edit]
        result = old[part].copy()
        if len(sub):
            images = gray[edit]
            refs = truth[sub]
            jobs = [(images[k:k + 12], refs[k:k + 12]) for k in range(0, len(sub), 12)]
            result[edit] = np.concatenate(pool.map(score_batch, jobs, chunksize=1))
        score[part] = result
        changed[part] = edit
        joint.gate.checkpoint(checkpoint, dict(rows=part, score=result, changed=edit))
    return score, changed


def inner_settings(ctx, mouse, bank, folder, memo, pool):
    ids, pix = ctx["ids"], ctx["pix"]
    cache = joint.CACHE / folder.name
    rotation_paths = [[cache / f"r{r}_s{s}.npz" for s in range(3)] for r in range(3)]
    confidence = []
    for parts in rotation_paths:
        values = []
        for path in parts:
            with np.load(path) as z:
                values.append(z["ship"].max(1))
        confidence.append(np.concatenate(values))
    scored = []
    arms = ARMS
    for hold, parts in enumerate(rotation_paths):
        previous = np.concatenate([c for i, c in enumerate(confidence) if i != hold])
        bounds = dict(zip(QUANTILES, np.quantile(previous, QUANTILES)))
        cells = []
        for day, path in enumerate(parts):
            summary_path = folder / f"inner_r{hold}_s{day}_summary.npz"
            if summary_path.exists():
                with np.load(summary_path) as z:
                    cells.append(z["delta"])
                continue
            with np.load(path) as z:
                ship, baseline = z["ship"], z["baseline"]
            assert len(baseline) == joint.rf.N
            conf = ship.max(1)
            use = conf <= bounds[max(QUANTILES)]
            old = np.zeros(len(ids), dtype=np.float32)
            old[use] = eval_ocf_closed_bank(ids[baseline[use]], ids[use], pix, memo, n_workers=2)
            stem = f"inner_r{hold}_s{day}"
            deltas = {}
            for arm in arms:
                score, _ = score_variant(ship, baseline, pix[ids], old, use, bank, arm, folder, stem, pool)
                for quantile in QUANTILES:
                    cut = conf <= bounds[quantile]
                    deltas[(arm, quantile)] = (score[cut] - old[cut]).sum(dtype=np.float64) / len(ids)
            day_delta = np.array([deltas.get(k, np.nan) for k in GRID])
            joint.gate.checkpoint(summary_path, dict(delta=day_delta))
            cells.append(day_delta)
        scored.append(np.mean(cells, axis=0))
        print(ctx["f"], mouse, "inner repeat", hold + 1, np.round(scored[-1], 5), flush=True)
        if hold == 0 and max(scored[0][2:]) < max(scored[0][:2]) - PRUNE_MARGIN:
            arms = ("soften_strokes",)
            print(ctx["f"], mouse, "pruned nearby strokes on first inner rotation", flush=True)
    table = np.stack(scored)
    allowed = np.array([arm in arms for arm, _ in GRID])
    mean = np.full(len(GRID), -np.inf)
    mean[allowed] = table[:, allowed].mean(0)
    best = int(mean.argmax())
    arm, quantile = GRID[best]
    threshold = float(np.quantile(np.concatenate(confidence), quantile))
    return dict(arm=arm, confidence_quantile=quantile, threshold=threshold,
                inner_abstain_preferred=bool(mean[best] <= 0),
                pruned_arms=[arm for arm in ARMS if arm not in arms],
                inner_exact_deltas=[[float(x) if np.isfinite(x) else None for x in row] for row in table])


def outer(ctx, mouse, bank, settings, folder, pool):
    f, ids = ctx["f"], ctx["ids"]
    with np.load(stroke.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        probs = z["revised"]
    with np.load(stroke.EXP70 / f"f{f}_{mouse}.npz") as z:
        truth, pred, old = (z[k] for k in ("truth", "pred", "score"))
    baseline = (probs @ ctx["utility"].T).argmax(2)
    np.testing.assert_array_equal(truth, np.tile(ids, 3))
    np.testing.assert_array_equal(ids[baseline.ravel()], pred)
    old_blocks = old.reshape(3, len(ids))
    scores, changed, eligible = [], [], []
    for day, (ship, choice, control) in enumerate(zip(probs, baseline, old_blocks)):
        use = ship.max(1) <= settings["threshold"]
        score, edit = score_variant(ship, choice, ctx["pix"][ids], control, use, bank,
                                    settings["arm"], folder, f"outer_s{day}", pool)
        scores.append(score)
        changed.append(edit)
        eligible.append(use)
    score, changed, eligible = map(np.concatenate, (scores, changed, eligible))
    assert len(score) == 7224 and np.isfinite(score).all()
    return dict(old=old, score=score, changed=changed, eligible=eligible)


def summary(cells, seed):
    def vec(key):
        return np.concatenate([c[key] for c in cells])
    old, score, changed = vec("old"), vec("score"), vec("changed")
    return dict(rows=len(old), eligible=int(vec("eligible").sum()), changed=int(changed.sum()),
                exact_ocf=stroke.stats(score, old, joint.rf.N, seed),
                changed_only_delta=float((score[changed] - old[changed]).mean()) if changed.any() else None)


def demo():
    with np.load(load_paths().demo / "train/pictures.npz") as d:
        images = d["images"][:5]
    bank = bank_for(images)
    p = np.full((len(images), len(images)), 1 / len(images), dtype=np.float32)
    labels = np.arange(len(images))
    for arm in ARMS:
        image = render(p, labels, bank, arm)
        assert image.shape == images.shape and image.dtype == np.uint8
        assert np.all(np.any(image > 0, axis=(1, 2)))
        assert np.isfinite(score_batch((image, images))).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    demo()
    OUT.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, top=TOP, seed=SEED, grid=GRID,
                  prune_margin=PRUNE_MARGIN,
                  protocol="Keep the shipped exp70 MBR glyph as anchor. Quantize grayscale outputs to uint8 and score with official OCF. Compare confidence-gated attenuation of weak strokes versus nearby supported grayscale ink. Use only exp70 probabilities and training-bank pixels. Prune nearby ink after the first complete inner rotation if its best cutoff falls more than 0.25 OCF behind stroke attenuation. Tune the surviving arm and 20th or 40th percentile confidence cutoff on all inner rows, calibrating percentile bounds on other rotations. Score unchanged rows exactly from their identical baseline pixels and evaluate the best active intervention on every outer query even when abstention wins inner validation.")
    dest = OUT / ("REPORT.json" if args.fold is None else f"REPORT_f{args.fold}.json")
    with get_context("spawn").Pool(args.workers) as pool:
        for f in ((0, 1) if args.fold is None else (args.fold,)):
            ctx = stroke.fold_context(f)
            bank = bank_for(ctx["pix"][ctx["ids"]])
            memo_path = OUT / f"pairs_f{f}.npz"
            precomputed = stroke.RUNS / f"t3_joint_repeat_modes/pairs_f{f}.npz"
            if not precomputed.exists():
                precomputed = joint.OUT / memo_path.name
            memo = ExactPairOCFMemo(memo_path if memo_path.exists() else precomputed)
            memo.path = memo_path
            fold = report["folds"][str(f)] = {}
            cells = []
            for mouse in stroke.MICE:
                cell = OUT / f"f{f}_{mouse}.npz"
                if cell.exists():
                    with np.load(cell) as z:
                        data = dict(z)
                    settings = json.loads(str(data.pop("settings")))
                else:
                    folder = CACHE / cell.stem
                    folder.mkdir(exist_ok=True, parents=True)
                    settings = inner_settings(ctx, mouse, bank, folder, memo, pool)
                    print(f, mouse, "locked", settings["arm"], settings["confidence_quantile"], flush=True)
                    data = outer(ctx, mouse, bank, settings, folder, pool)
                    joint.gate.checkpoint(cell, dict(**data, settings=np.asarray(json.dumps(settings))))
                cells.append(data)
                fold[mouse] = dict(settings=settings, **summary([data], SEED + f))
                print(f, mouse, "outer exact", fold[mouse]["exact_ocf"]["delta_mean"], flush=True)
                stroke.save_json(dest, report)
            fold["pooled"] = summary(cells, SEED + f)
            stroke.save_json(dest, report)
    report["promotion_gate_pass"] = len(report["folds"]) == 2 and all(
        fold["pooled"]["exact_ocf"]["delta_mean"] >= .30 and fold["pooled"]["exact_ocf"]["z"] >= 2.5
        for fold in report["folds"].values())
    report["wall_s"] = time.monotonic() - start
    stroke.save_json(dest, report)


if __name__ == "__main__":
    main()
