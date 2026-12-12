"""Choose grayscale Task 3 actions by exact expected OCF over exp70's shortlist."""
import argparse
import json
import time
from multiprocessing import get_context

import numpy as np

from scripts import run_t3_grayscale_exp70 as gray
from siclink.metrics import float_to_uint8_png_pixels
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

joint, stroke = gray.joint, gray.stroke
OUT = stroke.RUNS / "t3_grayscale_mbr"
CACHE = joint.CACHE.parent / "t3_grayscale_mbr"
TOP = 3
BLENDS = (.18, .35)
QUANTILES = (.90, .95)
MARGINS = (0., .25)
GRID = [(quantile, margin) for quantile in QUANTILES for margin in MARGINS]
SEED = 23603
BLOCK = 96


def shortlist(p):
    first = p.shape[1] - TOP
    top = np.argpartition(p, first, axis=1)[:, -TOP:]
    prob = np.take_along_axis(p, top, axis=1)
    order = np.argsort(-prob, axis=1, kind="stable")
    return np.take_along_axis(top, order, axis=1), np.take_along_axis(prob, order, axis=1)


def render(hypotheses, weights, anchor, crisp, strength):
    average = np.einsum("rk,rkhw->rhw", weights, crisp[hypotheses])
    return float_to_uint8_png_pixels((1 - strength) * crisp[anchor] + strength * average)


def score_images(images, truth, pool):
    return np.concatenate(pool.map(gray.score_batch,
        [(images[k:k + 12], truth[k:k + 12]) for k in range(0, len(images), 12)], chunksize=1))


def crisp_expectations(hypotheses, weights, incumbent, ctx, memo):
    ids, pix = ctx["ids"], ctx["pix"]
    actions = np.column_stack((incumbent, hypotheses))
    shape = (len(actions), actions.shape[1], TOP)
    pred = np.broadcast_to(ids[actions, None], shape)
    gt = np.broadcast_to(ids[hypotheses][:, None, :], shape)
    scores = eval_ocf_closed_bank(pred.ravel(), gt.ravel(), pix, memo, n_workers=2).reshape(shape)
    expected = np.sum(scores * weights[:, None], axis=2)
    best = expected.argmax(1)
    rows = np.arange(len(best))
    return actions[rows, best], expected[rows, best], expected[:, 0]


def optimize(ctx, hypotheses, probability, baseline, use, crisp, folder, stem, memo, pool):
    """Compute OCF against model hypotheses before scoring real held-out glyphs."""
    selected = np.flatnonzero(use)
    gain = np.full(len(baseline), -np.inf, dtype=np.float32)
    anchor = baseline.copy()
    blend = np.zeros(len(baseline), dtype=np.int8)
    gray_gain_vs_shipped = gain.copy()
    crisp_cache = folder / f"{stem}_crisp.npz"
    if crisp_cache.exists():
        with np.load(crisp_cache) as z:
            np.testing.assert_array_equal(z["rows"], selected)
            crisp_results = [z[k] for k in ("anchor", "best", "shipped")]
    else:
        hyp = hypotheses[selected]
        weights = probability[selected] / probability[selected].sum(1, keepdims=True)
        crisp_results = crisp_expectations(hyp, weights, baseline[selected], ctx, memo)
        joint.gate.checkpoint(crisp_cache, dict(rows=selected, **dict(zip(("anchor", "best", "shipped"), crisp_results))))
    for start in range(0, len(selected), BLOCK):
        rows = selected[start:start + BLOCK]
        path = folder / f"{stem}_search_{start}.npz"
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(z["rows"], rows)
                gain[rows], anchor[rows], blend[rows] = (z[k] for k in ("gain", "anchor", "blend"))
                gray_gain_vs_shipped[rows] = z["gain_vs_shipped"]
            continue
        hyp = hypotheses[rows]
        weights = probability[rows] / probability[rows].sum(1, keepdims=True)
        picked, crisp_best, crisp_shipped = (a[start:start + BLOCK] for a in crisp_results)
        references = ctx["pix"][ctx["ids"][hyp]].reshape(-1, 64, 64)
        values = []
        for strength in BLENDS:
            gray_images = render(hyp, weights, picked, crisp, strength)
            scores = score_images(np.repeat(gray_images, TOP, axis=0), references, pool)
            valid = ((gray_images > 0) & (gray_images < 255)).any((1, 2))
            values.append(np.where(valid, np.sum(scores.reshape(len(rows), TOP) * weights, axis=1), -np.inf))
        expected = np.stack(values, axis=1)
        which = expected.argmax(1)
        gray_best = expected[np.arange(len(rows)), which]
        gain[rows] = gray_best - crisp_best
        gray_gain_vs_shipped[rows] = gray_best - crisp_shipped
        anchor[rows], blend[rows] = picked, which
        joint.gate.checkpoint(path, dict(rows=rows, gain=gain[rows], anchor=picked, blend=which,
                                         gain_vs_shipped=gray_gain_vs_shipped[rows]))
    return gain, anchor, blend, gray_gain_vs_shipped


def actual_scores(ctx, hypotheses, probability, anchor, blend, accepted, crisp, folder, stem, pool):
    """Score selected grayscale images against ground truth using PNG parity."""
    scores = np.zeros(len(anchor), dtype=np.float32)
    changed = np.zeros(len(anchor), dtype=bool)
    selected = np.flatnonzero(accepted)
    for start in range(0, len(selected), BLOCK):
        rows = selected[start:start + BLOCK]
        path = folder / f"{stem}_truth_{start}.npz"
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(rows, z["rows"])
                scores[rows], changed[rows] = z["score"], z["gray"]
            continue
        weights = probability[rows] / probability[rows].sum(1, keepdims=True)
        images = np.empty((len(rows), 64, 64), dtype=np.uint8)
        for choice, strength in enumerate(BLENDS):
            use = blend[rows] == choice
            if use.any():
                images[use] = render(hypotheses[rows[use]], weights[use], anchor[rows[use]], crisp, strength)
        gray_pixels = ((images > 0) & (images < 255)).any((1, 2))
        assert gray_pixels.all()
        result = score_images(images, ctx["pix"][ctx["ids"][rows]], pool)
        scores[rows], changed[rows] = result, gray_pixels
        joint.gate.checkpoint(path, dict(rows=rows, score=result, gray=gray_pixels))
    return scores, changed


def calibrate(ctx, mouse, crisp, folder, memo, pool):
    base = joint.CACHE / folder.name
    paths = [[base / f"r{r}_s{s}.npz" for s in range(3)] for r in range(3)]
    masses = []
    for parts in paths:
        blocks = []
        for path in parts:
            with np.load(path) as z:
                blocks.append(shortlist(z["ship"])[1].sum(1))
        masses.append(np.concatenate(blocks))
    table, activity = [], []
    for hold, parts in enumerate(paths):
        others = np.concatenate([v for j, v in enumerate(masses) if j != hold])
        cutoff = dict(zip(QUANTILES, np.quantile(others, QUANTILES)))
        days, counts = [], []
        for day, path in enumerate(parts):
            stem = f"inner_r{hold}_s{day}"
            summary_path = folder / f"{stem}_summary.npz"
            if summary_path.exists():
                with np.load(summary_path) as z:
                    days.append(z["delta"])
                    counts.append(z["count"])
                continue
            with np.load(path) as z:
                hypotheses, p = shortlist(z["ship"])
                baseline = z["baseline"]
            assert len(baseline) == joint.rf.N
            mass = p.sum(1)
            use = mass >= cutoff[min(QUANTILES)]
            gain, anchor, blend, _ = optimize(ctx, hypotheses, p, baseline, use, crisp, folder, stem, memo, pool)
            accepted = use & (gain > min(MARGINS))
            actual, _ = actual_scores(ctx, hypotheses, p, anchor, blend, accepted, crisp, folder, stem, pool)
            old = np.zeros(len(baseline), dtype=np.float32)
            if accepted.any():
                ids = ctx["ids"]
                old[accepted] = eval_ocf_closed_bank(ids[baseline[accepted]], ids[accepted], ctx["pix"], memo,
                                                    n_workers=2)
            masks = [(mass >= cutoff[q]) & (gain > m) for q, m in GRID]
            delta = np.array([(actual[mask] - old[mask]).sum(dtype=np.float64) / len(baseline) for mask in masks])
            count = np.array([mask.sum() for mask in masks])
            joint.gate.checkpoint(summary_path, dict(delta=delta, count=count))
            days.append(delta)
            counts.append(count)
        table.append(np.mean(days, axis=0))
        activity.append(np.sum(counts, axis=0))
        print(ctx["f"], mouse, "inner", hold + 1, np.round(table[-1], 5), activity[-1], flush=True)
        if hold == 1 and not np.any(activity):
            print(ctx["f"], mouse, "no switches in two full inner rotations", flush=True)
            break
    mean = np.mean(table, axis=0)
    totals = np.sum(activity, axis=0)
    # Prefer an actual intervention for the diagnostic when pure abstention
    # is better. Prefer stricter gates on an exact tie.
    k = max(range(len(GRID)), key=lambda j: (bool(totals[j]), mean[j], *GRID[j])) if totals.any() else 0
    q, margin = GRID[k]
    return dict(mass_quantile=q, margin=margin, mass_cutoff=float(np.quantile(np.concatenate(masses), q)),
                inner_abstain_preferred=bool(mean[k] <= 0 or not totals[k]), inner_rotations=len(table),
                inner_exact_deltas=np.stack(table).tolist(), inner_changes=np.stack(activity).tolist())


def outer(ctx, mouse, crisp, settings, folder, memo, pool):
    f, ids = ctx["f"], ctx["ids"]
    with np.load(stroke.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        ship = z["revised"]
    with np.load(stroke.EXP70 / f"f{f}_{mouse}.npz") as z:
        truth, base_pred, old = (z[k] for k in ("truth", "pred", "score"))
    baseline = (ship @ ctx["utility"].T).argmax(2)
    np.testing.assert_array_equal(truth, np.tile(ids, 3))
    np.testing.assert_array_equal(ids[baseline.ravel()], base_pred)
    rows = []
    for day, (probs, incumbent, control) in enumerate(zip(ship, baseline, old.reshape(3, len(ids)))):
        hyp, p = shortlist(probs)
        use = p.sum(1) >= settings["mass_cutoff"]
        stem = f"outer_s{day}"
        gain, anchor, blend, vs_ship = optimize(ctx, hyp, p, incumbent, use, crisp, folder, stem, memo, pool)
        chosen = use & (gain > settings["margin"])
        actual, changed = actual_scores(ctx, hyp, p, anchor, blend, chosen, crisp, folder, stem, pool)
        np.testing.assert_array_equal(changed, chosen)
        rows.append(dict(old=control, score=np.where(changed, actual, control), searched=use, changed=changed,
                         expected_gain=np.where(changed, gain, 0), expected_gain_vs_shipped=np.where(changed, vs_ship, 0)))
    out = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    assert len(out["score"]) == 7224 and np.isfinite(out["score"]).all()
    return out


def summary(cells, seed):
    def vec(key):
        return np.concatenate([c[key] for c in cells])

    old, score, changed = vec("old"), vec("score"), vec("changed")
    return dict(rows=len(old), searched=int(vec("searched").sum()), changed=int(changed.sum()),
                exact_ocf=stroke.stats(score, old, joint.rf.N, seed),
                changed_only_delta=float((score[changed] - old[changed]).mean()) if changed.any() else None,
                changed_expected_gain_over_crisp=float(vec("expected_gain")[changed].mean()) if changed.any() else None,
                changed_expected_gain_over_shipped=float(vec("expected_gain_vs_shipped")[changed].mean()) if changed.any() else None)


def demo():
    with np.load(load_paths().demo / "train/pictures.npz") as z:
        pix = z["images"][:5]
    # Fixed example posterior verifies ordering, normalization, and PNG scoring.
    p = np.array([[.05, .1, .2, .25, .4]], dtype=np.float32)
    hyp, prob = shortlist(p)
    np.testing.assert_array_equal(hyp, [[4, 3, 2]])
    weights = prob / prob.sum(1, keepdims=True)
    rendered = render(hyp, weights, np.array([0]), (pix >= 128).astype(np.float32), BLENDS[0])
    assert rendered.shape == (1, 64, 64) and rendered.dtype == np.uint8
    assert np.isfinite(gray.score_batch((rendered, pix[:1]))).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    demo()
    OUT.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, seeds=[SEED],
                  top_hypotheses=TOP, grayscale_blends=BLENDS, gate_grid=GRID,
                  protocol="For queries with concentrated exp70 shortlist mass, normalize the top three probabilities. Use exact PNG OCF against those hypotheses to select the best crisp glyph among the shipped MBR and three hypotheses. Score two grayscale interpolations between that crisp anchor and the posterior-weighted average, and emit the best grayscale only when it beats every crisp action on expected OCF by the chosen margin. Keep shipped exp70 otherwise. Cross-fit the top-three mass quantile across inner repeat rotations, and tune its cutoff and margin by exact held-out OCF on all inner queries. If two full inner rotations produce no switches at any setting, stop calibration for that cell and freeze the broadest search gate with zero margin for the outer diagnostic. Evaluate the frozen policy on both full folds.")
    dest = OUT / ("REPORT.json" if args.fold is None else f"REPORT_f{args.fold}.json")
    with get_context("spawn").Pool(args.workers) as pool:
        for f in ((0, 1) if args.fold is None else (args.fold,)):
            ctx = stroke.fold_context(f)
            crisp = (ctx["pix"][ctx["ids"]] >= 128).astype(np.float32)
            memo_path = OUT / f"pairs_f{f}.npz"
            memo = ExactPairOCFMemo(memo_path if memo_path.exists() else gray.OUT / memo_path.name)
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
                    settings = calibrate(ctx, mouse, crisp, folder, memo, pool)
                    print(f, mouse, "locked", settings, flush=True)
                    data = outer(ctx, mouse, crisp, settings, folder, memo, pool)
                    joint.gate.checkpoint(cell, dict(**data, settings=np.asarray(json.dumps(settings))))
                cells.append(data)
                fold[mouse] = dict(settings=settings, **summary([data], SEED + f))
                print(f, mouse, "outer", fold[mouse]["exact_ocf"]["delta_mean"], flush=True)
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
