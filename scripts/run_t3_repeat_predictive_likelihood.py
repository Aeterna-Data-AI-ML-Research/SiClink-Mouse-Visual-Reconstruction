"""Test glyph-specific uncertainty and within-day repeat mixtures on Task 3."""
import argparse
import json
import time

import numpy as np
from scipy.special import logsumexp

from scripts import run_t3_repeat_noise_likelihood as common
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths
from siclink.exp28_krr_assign.baseline import load_block

stroke, joint = common.stroke, common.joint
OUT = stroke.RUNS / "t3_repeat_predictive_likelihood"
CACHE = common.CACHE.parent / "t3_repeat_predictive_likelihood"
ARMS = ("glyph_variance", "repeat_mixture")
CONTROLS = {arm: arm + "_shuffled" for arm in ARMS}
MIX = common.MIX
SEED = 23303
SINGLE_N = 2408
LOCAL_VAR_WEIGHT = .25
RESIDUAL_WEIGHT = .35


def zrow(a):
    a -= a.mean(1, keepdims=True)
    return a / np.maximum(a.std(1, keepdims=True), 1e-5)


def blocks(data, source, held, smooth, shuffled=None):
    train = data[:, :, source]
    transform = common.estimate(train, shared_noise=True, filter_modes=False)
    centroids = train.mean(2)
    center = centroids.mean(1, keepdims=True)
    means = (centroids - center) @ transform
    observations = (data[:, :, held] - center) @ transform
    residuals = (train - centroids[:, :, None]) @ transform
    grouped_variance = np.square(residuals).mean((0, 2)) * len(source) / (len(source) - 1)
    global_variance = np.maximum(grouped_variance.mean(0, keepdims=True), .1)
    mixed_variance = (1 - LOCAL_VAR_WEIGHT) * global_variance + LOCAL_VAR_WEIGHT * grouped_variance
    pooled = means.mean(0)
    for observed, gallery, deviations in zip(observations, means, residuals):
        bank = .65 * gallery + .35 * pooled
        bank = .25 * bank + .75 * (smooth @ bank)
        yield observed, bank, deviations, mixed_variance, shuffled


def likelihood(block, arm, shuffle=False):
    q, bank, deviations, variance, shuffled = block
    if arm == "glyph_variance":
        v = variance[shuffled] if shuffle else variance
        inv = 1 / v
        return zrow(q @ (bank * inv).T - .5 * ((q * q) @ inv.T
                    + (bank * bank * inv).sum(1) + np.log(v).sum(1)))
    resid = deviations[shuffled] if shuffle else deviations
    states = bank[:, None] + RESIDUAL_WEIGHT * resid
    scores = [q @ mean.T - .5 * (mean * mean).sum(1) for mean in states.transpose(1, 0, 2)]
    return zrow(logsumexp(scores, axis=0))


def tune(ctx, data, smooth, folder, memo):
    settings = {}
    for arm in ARMS:
        rotations = []
        for hold in range(3):
            sources = [r for r in range(3) if r != hold]
            per_day = []
            for day, block in enumerate(blocks(data, sources, hold, smooth)):
                path = folder / f"{arm}_r{hold}_s{day}.npz"
                if path.exists():
                    with np.load(path) as z:
                        per_day.append(z["delta"])
                    continue
                with np.load(joint.CACHE / folder.name / f"r{hold}_s{day}.npz") as z:
                    ship, baseline = z["ship"], z["baseline"]
                evidence = likelihood(block, arm)
                preds = np.stack([common.decode(ship, evidence, w, ctx["utility"])[1] for w in MIX])
                delta = joint.rf_soft.exact_delta(baseline, preds, ctx, memo)
                joint.gate.checkpoint(path, dict(delta=delta))
                per_day.append(delta)
            rotations.append(np.mean(per_day, axis=0))
        scores = np.stack(rotations)
        av = scores.mean(0)
        selected = int(av.argmax())
        settings[arm] = dict(mix=MIX[selected], inner_ocf_delta=scores.tolist(),
                             inner_abstain_preferred=bool(av[selected] <= 0))
        print(ctx["f"], folder.name, arm, "inner exact OCF", np.round(av, 5), flush=True)
    return settings


def evaluate(ctx, mouse, data, smooth, settings, memo):
    f, ids, utility = ctx["f"], ctx["ids"], ctx["utility"]
    with np.load(stroke.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        ships = z["revised"]
    with np.load(stroke.EXP70 / f"f{f}_{mouse}.npz") as z:
        truth, old, old_pred, hit = (z[k] for k in ("truth", "score", "pred", "new"))
    np.testing.assert_array_equal(truth, np.tile(ids, 3))
    np.testing.assert_array_equal(ids[(ships @ utility.T).argmax(-1).ravel()], old_pred)
    np.testing.assert_array_equal(np.concatenate([stroke.hit100(p) for p in ships]), hit)
    shuffled = np.random.default_rng(SEED + 100 * f + int(mouse[-1])).permutation(SINGLE_N)
    rows = {name: [] for name in (*ARMS, *CONTROLS.values())}
    for ship, block in zip(ships, blocks(data, [0, 1, 2], 3, smooth, shuffled)):
        for arm in ARMS:
            for name in (arm, CONTROLS[arm]):
                evidence = likelihood(block, arm, shuffle=name != arm)
                post, pred = common.decode(ship, evidence, settings[arm]["mix"], utility)
                rows[name].append((ids[pred], stroke.hit100(post), stroke.hit100(evidence)))
    result = dict(old=old, old_pred=old_pred, hit=hit)
    for name, pieces in rows.items():
        pred, new_hit, solo = map(np.concatenate, zip(*pieces))
        changed = pred != old_pred
        scores = old.copy()
        scores[changed] = eval_ocf_closed_bank(pred[changed], truth[changed], ctx["pix"], memo, n_workers=4)
        assert len(scores) == 7224
        result.update({name+"_score":scores, name+"_hit":new_hit, name+"_solo":solo, name+"_changed":changed})
    return result


def demo():
    path = load_paths().demo / "train/mice1/session1.npz"
    raw = load_block(path, 134, [(i, i + 1) for i in range(25)])["X"]
    x = np.resize(raw[:, :8], (5, 4, 8, 25))
    data = np.stack([common.feature_windows(y, common.COARSE) for y in (x, x[::-1])])
    for block in blocks(data, [0, 1, 2], 3, np.eye(5), shuffled=np.arange(4, -1, -1)):
        for arm in ARMS:
            for shuffle in (False, True):
                score = likelihood(block, arm, shuffle=shuffle)
                assert score.shape == (5, 5) and np.isfinite(score).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1))
    args = parser.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    demo()
    start = time.monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / ("REPORT.json" if args.fold is None else f"REPORT_f{args.fold}.json")
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, mix=MIX, seed=SEED,
                  local_variance_weight=LOCAL_VAR_WEIGHT, template_deviation_weight=RESIDUAL_WEIGHT,
                  protocol="Estimate covariance from training-repeat residuals, keeping matched gallery means across arms. Test per-glyph diagonal predictive variance against a Gaussian mixture of shrunken same-day repeat templates. Shuffle only the per-glyph variance or repeat deviation, retaining the glyph's mean. Lock exp70 fusion on full inner rotations by exact OCF, then score both full folds.")
    names = (*ARMS, *CONTROLS.values())
    for f in ((0, 1) if args.fold is None else (args.fold,)):
        ctx = stroke.fold_context(f)
        H = (ctx["kernel"]["K_tt"] @ ctx["kernel"]["K_inv"]).astype(np.float32)
        memo_path = OUT / f"pairs_f{f}.npz"
        seed = common.OUT / memo_path.name
        if not seed.exists():
            seed = stroke.RUNS / "t3_joint_ocf_listwise" / memo_path.name
        memo = ExactPairOCFMemo(memo_path if memo_path.exists() else seed)
        memo.path = memo_path
        fold = report["folds"][str(f)] = {}
        cells = []
        for mouse in stroke.MICE:
            checkpoint = OUT / f"f{f}_{mouse}.npz"
            if checkpoint.exists():
                with np.load(checkpoint) as z:
                    result = dict(z)
                settings = json.loads(str(result.pop("settings")))
            else:
                raw, _ = stroke.mouse_raw(ctx, mouse)
                data = np.stack([common.feature_windows(x, common.COARSE) for x in raw])
                folder = CACHE / checkpoint.stem
                folder.mkdir(exist_ok=True, parents=True)
                settings = tune(ctx, data, H, folder, memo)
                result = evaluate(ctx, mouse, data, H, settings, memo)
                joint.gate.checkpoint(checkpoint, dict(**result, settings=np.asarray(json.dumps(settings))))
            cells.append(result)
            fold[mouse] = dict(settings=settings, arms=common.summary([result], SEED + f, names))
            print(f, mouse, "outer done", flush=True)
            stroke.save_json(dest, report)
        fold["pooled"] = common.summary(cells, SEED + f, names)
        stroke.save_json(dest, report)
    report["promotion_gate_pass"] = {name: len(report["folds"]) == 2 and all(
        cell["pooled"][name]["exact_ocf"]["delta_mean"] >= .30
        and cell["pooled"][name]["exact_ocf"]["z"] >= 2.5
        for cell in report["folds"].values()) for name in ARMS}
    report["wall_s"] = time.monotonic() - start
    stroke.save_json(dest, report)


if __name__ == "__main__":
    main()
