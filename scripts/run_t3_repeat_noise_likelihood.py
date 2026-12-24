"""Within-glyph noise estimates and reproducible population modes for Task 3."""
import argparse
import json
import time

import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax

from scripts import run_t3_joint_reranker as joint
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

stroke = joint.stroke
OUT = stroke.RUNS / "t3_repeat_noise_likelihood"
CACHE = joint.CACHE.parent / "t3_repeat_noise_likelihood"
ARMS = ("diagonal", "shared_noise", "reliable_modes", "fine_reliable_modes")
MIX = (.04, .12)
SEED = 23203
COARSE = (3, 7, 11, 16, 24)
FINE = (3, 5, 7, 9, 11, 13, 16, 20, 24)


def feature_windows(raw, edges):
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in zip(edges, edges[1:])], axis=-1)
    return (2 * np.sqrt(counts + .375)).reshape(*raw.shape[:-2], -1).astype(np.float32)


def estimate(source, shared_noise, filter_modes):
    """Separate same-stimulus repeat noise from between-glyph signal."""
    days, glyphs, repeats, width = source.shape
    mean = source.mean(2)
    noise = (source - mean[:, :, None]).reshape(-1, width)
    covariance = (noise.T @ noise) / (days * glyphs * (repeats - 1))
    diagonal = np.maximum(covariance.diagonal(), .04)
    scale = 1 / np.sqrt(diagonal)
    if not shared_noise:
        return np.diag(scale)
    correlation = covariance * scale[:, None] * scale
    shrink = .5 * correlation + .5 * np.eye(width, dtype=np.float32)
    values, vectors = eigh(shrink, check_finite=False)
    white = scale[:, None] * vectors * (1 / np.sqrt(np.maximum(values, .20)))
    if not filter_modes:
        return white
    signal = ((mean - mean.mean(1, keepdims=True)) @ white).reshape(-1, width)
    within = white.T @ covariance @ white
    signal_covariance = (signal.T @ signal) / len(signal) - within / repeats
    values, vectors = eigh(signal_covariance, check_finite=False)
    strength = np.maximum(values, 0)
    weight = np.sqrt(strength / (strength + .30))
    return (white @ vectors) * weight


def block_evidence(source, query, smooth, transform):
    means = source.mean(2)
    center = means.mean(1, keepdims=True)
    means = (means - center) @ transform
    pooled = means.mean(0)
    for day, (gallery, observed) in enumerate(zip(means, (query - center) @ transform)):
        bank = .65 * gallery + .35 * pooled
        bank = .25 * bank + .75 * (smooth @ bank)
        logits = observed @ bank.T - .5 * np.square(bank).sum(1)
        logits -= logits.mean(1, keepdims=True)
        logits /= np.maximum(logits.std(1, keepdims=True), 1e-5)
        yield logits


def features(raw):
    return {name: np.stack([feature_windows(d, edges) for d in raw])
            for name, edges in (("coarse", COARSE), ("fine", FINE))}


def models(data, fit_repeats):
    maps = (("coarse", False, False), ("coarse", True, False), ("coarse", True, True),
            ("fine", True, True))
    for name, (key, shared_noise, filter_modes) in zip(ARMS, maps):
        source = data[key][:, :, fit_repeats]
        yield name, key, estimate(source, shared_noise, filter_modes)


def decode(ship, evidence, mix, utility):
    p = softmax(np.log(np.maximum(ship, 1e-30)) + mix * evidence, axis=1)
    return p, (p @ utility.T).argmax(1)


def inner(ctx, mouse, data, smooth, folder, memo):
    utility = ctx["utility"]
    vals = {}
    for held in range(3):
        source = [r for r in range(3) if r != held]
        count = 0
        for arm, key, transform in models(data, source):
            evidence_blocks = block_evidence(data[key][:, :, source], data[key][:, :, held], smooth, transform)
            deltas = []
            for day, evidence in enumerate(evidence_blocks):
                path = folder / f"{arm}_r{held}_s{day}.npz"
                if path.exists():
                    with np.load(path) as z:
                        deltas.append(z["delta"])
                    continue
                candidate_cache = joint.CACHE / folder.name / f"r{held}_s{day}.npz"
                with np.load(candidate_cache) as z:
                    ship, baseline = z["ship"], z["baseline"]
                pred = np.stack([decode(ship, evidence, w, utility)[1] for w in MIX])
                delta = joint.rf_soft.exact_delta(baseline, pred, ctx, memo)
                joint.gate.checkpoint(path, dict(delta=delta))
                deltas.append(delta)
            assert len(deltas) == 3
            count += 1
            vals.setdefault(arm, []).append(np.mean(deltas, axis=0).tolist())
        assert count == len(ARMS)
        print(ctx["f"], mouse, "inner", held + 1, {arm: np.round(vals[arm][-1], 4).tolist() for arm in ARMS}, flush=True)
    settings = {}
    for arm in ARMS:
        av = np.asarray(vals[arm]).mean(0)
        choice = int(av.argmax())
        settings[arm] = dict(mix=MIX[choice], inner_delta_by_repeat=vals[arm],
                             inner_abstain_preferred=bool(av[choice] <= 0))
    return settings


def evaluate(ctx, mouse, data, smooth, settings, memo):
    f, ids, utility = ctx["f"], ctx["ids"], ctx["utility"]
    with np.load(stroke.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        ship = z["revised"]
    with np.load(stroke.EXP70 / f"f{f}_{mouse}.npz") as z:
        truth, old, old_pred, hit = (z[k] for k in ("truth", "score", "pred", "new"))
    np.testing.assert_array_equal(truth, np.tile(ids, 3))
    np.testing.assert_array_equal(ids[(ship @ utility.T).argmax(-1).ravel()], old_pred)
    np.testing.assert_array_equal(np.concatenate([stroke.hit100(p) for p in ship]), hit)
    result = dict(old=old, old_pred=old_pred, hit=hit)
    control = np.random.default_rng(SEED + 100 * f + int(mouse[-1])).permutation(len(ids))
    for arm, key, transform in models(data, [0, 1, 2]):
        stream = block_evidence(data[key][:, :, :3], data[key][:, :, 3], smooth, transform)
        outcomes = {arm: []}
        if arm == "reliable_modes":
            outcomes["mismatched_glyph_control"] = []
        for p, evidence in zip(ship, stream):
            for name, rows in outcomes.items():
                z = evidence if name == arm else evidence[:, control]
                posterior, pred = decode(p, z, settings[arm]["mix"], utility)
                rows.append((ids[pred], stroke.hit100(posterior), stroke.hit100(z)))
        for name, rows in outcomes.items():
            pred, fused_hit, standalone_hit = map(np.concatenate, zip(*rows))
            assert len(pred) == 7224
            changed = pred != old_pred
            score = old.copy()
            score[changed] = eval_ocf_closed_bank(pred[changed], truth[changed], ctx["pix"], memo, n_workers=4)
            result.update({name+"_score": score, name+"_hit": fused_hit, name+"_solo": standalone_hit,
                           name+"_changed": changed})
    return result


def summary(cells, seed, arms=(*ARMS, "mismatched_glyph_control")):
    def stack(key):
        return np.concatenate([c[key] for c in cells])
    old, hit = stack("old"), stack("hit")
    result = {}
    for name in arms:
        new = stack(name+"_hit")
        result[name] = dict(rows=len(new), exact_ocf=stroke.stats(stack(name+"_score"), old, joint.rf.N, seed),
                            recall100=stroke.stats(100 * new, 100 * hit, joint.rf.N, seed),
                            outside_recovered=int((~hit & new).sum()), old_hits_displaced=int((hit & ~new).sum()),
                            available_outside=int((~hit & stack(name+"_solo")).sum()),
                            changed=int(stack(name+"_changed").sum()))
    return result


def demo():
    paths = load_paths()
    from siclink.exp28_krr_assign.baseline import load_block
    x = load_block(paths.demo / "train/mice1/session1.npz", 134, [(i, i + 1) for i in range(25)])["X"]
    raw = np.resize(x[:, :8], (5, 4, 8, 25))
    data = features([raw, raw[::-1]])
    for arm, key, transform in models(data, [0, 1, 2]):
        stream = list(block_evidence(data[key][:, :, :3], data[key][:, :, 3], np.eye(5), transform))
        assert len(stream) == 2 and all(z.shape == (5, 5) and np.isfinite(z).all() for z in stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1))
    args = parser.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    demo()
    start = time.monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / ("REPORT.json" if args.fold is None else f"REPORT_f{args.fold}.json")
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, mix=MIX,
                  windows_10ms={"coarse":COARSE,"fine":FINE},
                  protocol="Estimate population covariance only from training-repeat residuals within each glyph and day. Diagnose diagonal variance, shared noise whitening, cross-repeat signal eigenvalue shrinkage, and a finer temporal grid. Freeze same-day and KRR-smoothed gallery weights. Select the exp70 log-posterior fusion weight on exact OCF in three inner held-out repeats. Apply frozen settings to every row of repeat four and compare with shipped exp70. Randomly permute gallery IDs as a negative control for the coarse signal-mode arm.")
    for f in ((0, 1) if args.fold is None else (args.fold,)):
        ctx = stroke.fold_context(f)
        H = (ctx["kernel"]["K_tt"] @ ctx["kernel"]["K_inv"]).astype(np.float32)
        memo_path = OUT / f"pairs_f{f}.npz"
        seed = stroke.RUNS / f"t3_joint_ocf_listwise/pairs_f{f}.npz"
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
                data = features(raw)
                folder = CACHE / checkpoint.stem
                folder.mkdir(exist_ok=True, parents=True)
                settings = inner(ctx, mouse, data, H, folder, memo)
                result = evaluate(ctx, mouse, data, H, settings, memo)
                joint.gate.checkpoint(checkpoint, dict(**result, settings=np.asarray(json.dumps(settings))))
            cells.append(result)
            fold[mouse] = dict(settings=settings, arms=summary([result], SEED + f))
            print(f, mouse, "outer done", flush=True)
            stroke.save_json(dest, report)
        fold["pooled"] = summary(cells, SEED + f)
        stroke.save_json(dest, report)
    report["promotion_gate_pass"] = {name: len(report["folds"]) == 2 and all(
        cell["pooled"][name]["exact_ocf"]["delta_mean"] >= .30 and cell["pooled"][name]["exact_ocf"]["z"] >= 2.5
        for cell in report["folds"].values()) for name in ARMS}
    report["wall_s"] = time.monotonic() - start
    stroke.save_json(dest, report)


if __name__ == "__main__":
    main()
