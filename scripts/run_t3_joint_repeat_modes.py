"""Add the repeat-stable spike decoder to the joint Task 3 candidate pool."""
import argparse
import json
import time

import numpy as np
import torch
from scipy.special import softmax

from scripts import run_t3_joint_reranker as joint
from scripts import run_t3_repeat_noise_likelihood as noise
from siclink.ocf_bank import ExactPairOCFMemo
from siclink.paths import ALLOW_KAGGLE_SUBMIT

stroke, rf = joint.stroke, joint.rf
OUT = stroke.RUNS / "t3_joint_repeat_modes"
CACHE = joint.CACHE.parent / "t3_joint_repeat_modes"
# Match the scale of the RF and stroke-map posterior features. This
# monotone transform preserves every repeat-mode top-100 list.
MODE_LOGIT_SCALE = 1.5


def posterior_blocks(data, source, held, smooth):
    fit = data[:, :, source]
    transform = noise.estimate(fit, shared_noise=True, filter_modes=True)
    return [softmax(MODE_LOGIT_SCALE * z, axis=1)
            for z in noise.block_evidence(fit, data[:, :, held], smooth, transform)]


def prepare(ctx, mouse, train, maps, design, data, smooth, folder):
    rotations = []
    for hold in range(3):
        paths = [folder / f"r{hold}_s{day}.npz" for day in range(3)]
        if not all(path.exists() for path in paths):
            source = [r for r in range(3) if r != hold]
            mode = posterior_blocks(data, source, hold, smooth)
            paths = joint.inner_blocks(ctx, mouse, train, maps, design, hold, folder, repeat_modes=mode)
        rotations.append(paths)
    return rotations


def compare_outer(ctx, mouse, raw, train, maps, design, data, smooth, model, settings, memo):
    posteriors = posterior_blocks(data, [0, 1, 2], 3, smooth)
    result = joint.outer(ctx, mouse, raw, train, maps, design, model, settings["mix"], memo,
                         repeat_modes=posteriors)
    name = f"f{ctx['f']}_{mouse}.npz"
    with np.load(joint.OUT / name) as prior:
        for key in ("old_hit", "old_score"):
            np.testing.assert_array_equal(result[key], prior[key])
        np.testing.assert_array_equal(result["available"][:, :3], prior["available"])
        result["current_score"] = prior["score"]
        result["current_hit"] = prior["new_hit"]
    with np.load(noise.OUT / name) as mode:
        np.testing.assert_array_equal(result["available"][:, 3], mode["reliable_modes_solo"])
    return result


def summarize(cells, seed):
    def stack(key):
        return np.concatenate([cell[key] for cell in cells])

    baseline, current, hit = (stack(k) for k in ("old_hit", "current_hit", "new_hit"))
    available = stack("available")
    old_union = available[:, :3].any(1)
    expanded = available.any(1)
    repeat_only = ~old_union & available[:, 3]
    miss = ~baseline
    return dict(
        rows=len(baseline), exp70_misses=int(miss.sum()),
        existing_pool_recall_pct=float(100 * old_union.mean()),
        expanded_pool_recall_pct=float(100 * expanded.mean()),
        repeat_only_available=int(repeat_only.sum()),
        repeat_only_recovered=int((repeat_only & hit).sum()),
        repeat_only_recovered_current=int((repeat_only & current).sum()),
        outside_recovered=int((miss & hit).sum()), outside_recovered_current=int((miss & current).sum()),
        outside_from_expanded_pool=int((miss & hit & expanded).sum()),
        displaced=int((baseline & ~hit).sum()), displaced_current=int((baseline & ~current).sum()),
        mean_union_size=float(stack("union_size").mean()), changed_predictions=int(stack("changed").sum()),
        vs_exp70=dict(recall100=stroke.stats(100 * hit, 100 * baseline, rf.N, seed),
                      exact_ocf=stroke.stats(stack("score"), stack("old_score"), rf.N, seed)),
        vs_current=dict(recall100=stroke.stats(100 * hit, 100 * current, rf.N, seed),
                        exact_ocf=stroke.stats(stack("score"), stack("current_score"), rf.N, seed)),
    )


def demo():
    noise.demo()
    joint.demo()
    rng = np.random.default_rng(joint.SEED)
    p = [softmax(rng.normal(size=(5, 130)), axis=1).astype(np.float32) for _ in range(4)]
    result = joint.candidate_union(*p[:3], np.eye(130, dtype=np.float32), repeat_modes=p[3])
    assert result["index"].shape == (5, 400) and result["available"].shape == (5, 4)
    for ids, keep in zip(result["index"], result["valid"]):
        assert len(set(ids[keep])) == keep.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1))
    args = parser.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    demo()
    OUT.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, seed=joint.SEED,
                  mix_grid=joint.MIX, mode_logit_scale=MODE_LOGIT_SCALE,
                  protocol="Append the top 100 coarse repeat-stable candidates, deduplicate, and include all four sources' scores and ranks. Keep the original correctness ranker architecture, sampled negatives, grid and expected-OCF decoder. Fit the repeat-stable metric only on the two source repeats for each inner rotation. Cross-fit rankers on other rotations to tune by exact OCF. Refit on all inner rotations, evaluate repeat four across both complete folds, and verify source availability against the prior runs.")
    dest = OUT / ("REPORT.json" if args.fold is None else f"REPORT_f{args.fold}.json")
    for f in ((0, 1) if args.fold is None else (args.fold,)):
        ctx = stroke.fold_context(f)
        pix = ctx["pix"][ctx["ids"]]
        maps = stroke.components(pix).astype(np.float32)
        design = rf.image_design(pix)
        smooth = (ctx["kernel"]["K_tt"] @ ctx["kernel"]["K_inv"]).astype(np.float32)
        memo_path = OUT / f"pairs_f{f}.npz"
        memo = ExactPairOCFMemo(memo_path if memo_path.exists() else noise.OUT / memo_path.name)
        memo.path = memo_path
        fold = report["folds"][str(f)] = {}
        cells = []
        for mouse in stroke.MICE:
            path = OUT / f"f{f}_{mouse}.npz"
            if path.exists():
                with np.load(path) as z:
                    result = dict(z)
                settings = json.loads(str(result.pop("settings")))
            else:
                raw, train = stroke.mouse_raw(ctx, mouse)
                data = np.stack([noise.feature_windows(day, noise.COARSE) for day in raw])
                folder = CACHE / path.stem
                folder.mkdir(exist_ok=True, parents=True)
                rotations = prepare(ctx, mouse, train, maps, design, data, smooth, folder)
                settings = joint.tune(ctx, mouse, rotations, folder, memo)
                model = joint.fit([p for rotation in rotations for p in rotation])
                result = compare_outer(ctx, mouse, raw, train, maps, design, data, smooth, model, settings, memo)
                joint.gate.checkpoint(path, dict(**result, settings=np.asarray(json.dumps(settings))))
            cells.append(result)
            fold[mouse] = dict(settings=settings, **summarize([result], joint.SEED + f))
            print(f, mouse, "outer OCF vs exp70", fold[mouse]["vs_exp70"]["exact_ocf"]["delta_mean"], flush=True)
            stroke.save_json(dest, report)
        fold["pooled"] = summarize(cells, joint.SEED + f)
        stroke.save_json(dest, report)
    report["promotion_gate_pass"] = len(report["folds"]) == 2 and all(
        cell["pooled"]["vs_exp70"]["exact_ocf"]["delta_mean"] >= .30
        and cell["pooled"]["vs_exp70"]["exact_ocf"]["z"] >= 2.5
        and cell["pooled"]["vs_current"]["exact_ocf"]["delta_mean"] > 0
        for cell in report["folds"].values()
    )
    report["wall_s"] = time.monotonic() - start
    stroke.save_json(dest, report)


if __name__ == "__main__":
    main()
