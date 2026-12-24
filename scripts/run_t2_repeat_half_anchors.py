"""Task 2 LDA anchor relabeling from separately decoded two-repeat halves."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from scripts import run_t2_shift_stable_pseudo as replay
from siclink.exp95a_core.folds import load_fold_ids
from siclink.ocf_bank import ExactPairOCFMemo
from siclink.paths import ALLOW_KAGGLE_SUBMIT


base = replay.base
ROOT = base.RUNS / "t2_repeat_half_anchors"
TOPK_ROOT = base.RUNS / "t2_repeat_half_topk_anchors"
HALVES = ((0, 1), (2, 3))
ARMS = {"log_odds_0.00": 0.0, "log_odds_0.75": 0.75, "log_odds_1.50": 1.5}
TOPK_ARMS = {f"k{k}_gain{gain:.2f}": (k, gain) for k in (5, 20) for gain in (0.75, 1.50)}
HALF_MAX_LOG_LOSS = 0.50
COUNT_WEIGHT = 0.50


def read(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def half_posteriors(xb, mouse, target, ids, kernel, H):
    """Source-fitted LDA and count views. Each target score sees one half only."""
    source = [day for day in range(3) if day != target]
    source_raw = [xb.raw[d].astype(np.float32) for d in source]
    # The shared Y9 builder expects four blocks. Padding uses source blocks only;
    # the first len(source) entries are exactly the days used for all fitting.
    source_idx = list(range(len(source)))
    bank = base.build_bank_Y9(source_raw + [source_raw[0]] * (4 - len(source)), source_idx, base.FIT_REPS)
    sw = bank["sqrt_w"].reshape(1, 1, bank["U"], 9).astype(np.float32)
    bursts = {}
    for d in (*source, target):
        path = replay.MASTER / f"raw_train_{mouse}_{xb.sess[d]}.npz"
        with np.load(path) as z:
            bursts[d] = 2 * np.sqrt(z["B"][ids].astype(np.float32) + 0.375)
    fit_burst = np.concatenate([bursts[d] for d in source], axis=1)
    mu, sd = fit_burst.mean((0, 1)), np.maximum(fit_burst.std((0, 1)), 0.05)
    mid = fit_burst.shape[1] // 2
    normalized = (fit_burst - mu) / sd
    rb = base._corr_cols(normalized[:, :mid].mean(1), normalized[:, mid:].mean(1))
    burst_weights = np.clip(rb, 0.01, 1.0) ** 0.375
    source_x = []
    for i, d in enumerate(source):
        b = ((bursts[d] - mu) / sd) * burst_weights
        x = np.concatenate([bank["Y9_sess"][i] * sw, b[..., None]], axis=-1).astype(np.float32)
        source_x.append((x - x.mean((0, 1))).reshape(len(ids), 4, -1))
    scale = np.mean([x.std((0, 1)) for x in source_x], axis=0)
    source_uw = np.mean([base.split_half_reliability(x) for x in source_raw], axis=0)
    source_uw = base.unit_w_dead(source_uw, 0.25)
    target_slot = len(source)
    source_counts = [x.sum(-1) for x in source_raw]
    answers = []
    for repeats in HALVES:
        raw = xb.raw[target][:, repeats].astype(np.float32)
        b = ((bursts[target][:, repeats] - mu) / sd) * burst_weights
        y = base.raw_Y9_unscaled(raw, bank["profile"], bank["filt"])
        # Per-half unlabeled centering and scale harmonization use no query
        # information from the opposite half or the four-repeat EXP192 logits.
        x = np.concatenate([y, b[..., None]], axis=-1).reshape(len(ids), len(repeats), -1).astype(np.float32)
        x = (x - x.mean((0, 1))) / np.maximum(x.std((0, 1)), 0.05) * scale
        cfg = base.Cfg([base.tens(v) for v in (*source_x, x)], source_uw, target_slot, source_idx, source_idx, H)
        day = base.e168.Day([*source_counts, raw.sum(-1)], source_idx, target_slot, kernel)
        rate = base.e168.gain_ll(day.y, day.r_ctrl, day.w)
        score = cfg.lz().cpu().numpy() + COUNT_WEIGHT * base.e182.zrow(rate).astype(np.float32)
        answers.append(base.e168.posterior(score.astype(np.float32), base.e168.TAU))
    return answers


def relabel(rows, labels, half_p, min_log_odds):
    pa, pb = half_p
    ia, ib = pa[rows].argmax(1), pb[rows].argmax(1)
    with np.errstate(divide="ignore"):
        log_a = np.log(np.maximum(pa[rows, ia], 1e-30)) - np.log(np.maximum(pa[rows, labels], 1e-30))
        log_b = np.log(np.maximum(pb[rows, ib], 1e-30)) - np.log(np.maximum(pb[rows, labels], 1e-30))
    strength = np.minimum(log_a, log_b)
    candidates = np.flatnonzero((ia == ib) & (ia != labels) & (strength >= min_log_odds))
    candidates = candidates[np.argsort(-strength[candidates], kind="stable")]
    used = set(labels.tolist())
    edited = labels.copy()
    for j in candidates:
        new = int(ia[j])
        if new in used:
            continue
        used.remove(int(labels[j]))
        used.add(new)
        edited[j] = new
    assert len(np.unique(edited)) == len(rows)
    return edited


def shared_candidates(half_p, max_k):
    """Store the candidate labels and the worse rank of each label across halves."""
    row_index = np.arange(len(half_p[0]))[:, None]
    ranked = []
    for p in half_p:
        top = np.argpartition(p, -max_k, axis=1)[:, -max_k:]
        order = np.argsort(-p[row_index, top], axis=1, kind="stable")
        ranked.append(np.take_along_axis(top, order, axis=1))
    rank_in_second = np.full(half_p[1].shape, max_k + 1, dtype=np.uint8)
    rank_in_second[row_index, ranked[1]] = np.arange(1, max_k + 1, dtype=np.uint8)
    joint_rank = np.maximum(np.arange(1, max_k + 1), rank_in_second[row_index, ranked[0]])
    return ranked[0], joint_rank


def relabel_topk(rows, labels, half_p, shortlist, shared_rank, k, min_joint_gain):
    candidates = shortlist[rows]
    row_index = rows[:, None]
    gains = []
    for p in half_p:
        log_new = np.log(np.maximum(p[row_index, candidates], 1e-30))
        log_old = np.log(np.maximum(p[rows, labels], 1e-30))[:, None]
        gains.append(log_new - log_old)
    joint = (gains[0] + gains[1]) / 2
    allowed = ((shared_rank[rows] <= k) & (candidates != labels[:, None])
               & (joint >= min_joint_gain) & (np.minimum(*gains) >= -HALF_MAX_LOG_LOSS))
    row, col = np.nonzero(allowed)
    order = np.argsort(-joint[row, col], kind="stable")
    used = set(labels.tolist())
    edited = labels.copy()
    for j, i in zip(row[order], col[order]):
        new = int(candidates[j, i])
        if edited[j] != labels[j] or new in used:
            continue
        used.remove(int(labels[j]))
        used.add(new)
        edited[j] = new
    assert len(np.unique(edited)) == len(rows)
    return edited


def demo():
    replay.demo()
    assert sorted(HALVES[0] + HALVES[1]) == [0, 1, 2, 3]
    p = np.array([[.2, .1, .6, .1], [.1, .2, .6, .1], [.2, .2, .2, .4], [.5, .1, .2, .2]])
    q = p.copy()
    q[2] = [.1, .7, .1, .1]
    rows, labels = np.arange(3), np.array([0, 1, 3])
    np.testing.assert_array_equal(relabel(rows, labels, (p, q), 0.0), [2, 1, 3])
    np.testing.assert_array_equal(relabel(rows, labels, (p, q), 1.5), labels)
    # The shared second choice can win even when the half top labels differ.
    p = np.array([[.50, .35, .10, .05]])
    q = np.array([[.05, .35, .10, .50]])
    top, ranks = shared_candidates((p, q), 2)
    rows, labels = np.array([0]), np.array([2])
    np.testing.assert_array_equal(relabel_topk(rows, labels, (p, q), top, ranks, 2, .75), [1])
    np.testing.assert_array_equal(relabel_topk(rows, labels, (p, q), top, ranks, 1, .75), [2])


def evaluate(xb, mouse, target, kernel, H, ink, util, memo, ctx, arms, out, topk):
    name = f"{mouse}_day{target}.npz"
    path = out / name
    if path.exists():
        cell = read(path)
        assert all(f"{arm}_labels" in cell for arm in arms)
        return cell
    old = read(replay.OUT / name)
    logits, lives, ldas, anchors, native_terms, _ = replay.prepare_cell(
        xb, mouse, target, kernel, H, ink, util, native_terms=target == 3,
    )
    rows = np.concatenate([a[0] for a in anchors])
    labels = np.concatenate([a[1] for a in anchors])
    np.testing.assert_array_equal(rows, old["exp192_anchor_rows"].ravel())
    np.testing.assert_array_equal(labels, old["exp192_anchor_labels"].ravel())
    if target == 3:
        pred = replay.decode(logits, lives, native_terms, util)
        np.testing.assert_array_equal(pred, old["exp192_pred"])
        del native_terms
    half_p = half_posteriors(xb, mouse, target, ctx["ids"], kernel, H)
    half_labels = np.stack([p.argmax(1) for p in half_p])
    result = {"exp192_score": old["exp192_score"], "exp192_pred": old["exp192_pred"],
              "exp192_labels": labels, "anchor_rows": rows, "half_labels": half_labels,
              "anchor_counts": np.array([len(a[0]) for a in anchors])}
    if topk:
        shortlist, shared_rank = shared_candidates(half_p, max(k for k, _ in TOPK_ARMS.values()))
        result["best_shared_rank"] = shared_rank.min(1)
    for arm in arms:
        if topk:
            k, gain = TOPK_ARMS[arm]
            corrected = [relabel_topk(r, lab, half_p, shortlist, shared_rank, k, gain) for r, lab in anchors]
        else:
            corrected = [relabel(r, lab, half_p, ARMS[arm]) for r, lab in anchors]
        terms = [lda.z_st(r, lab, base.KAP) for lda, (r, _), lab in zip(ldas, anchors, corrected)]
        pred = replay.decode(logits, lives, terms, util)
        score = base.exact_png(ctx["ids"][pred], ctx["ids"], ctx["pix"], memo, n_workers=3)
        assert score.shape == (2408,)
        result.update({f"{arm}_score": score, f"{arm}_pred": pred, f"{arm}_labels": np.concatenate(corrected)})
    replay.save_npz(path, **result)
    return result


def summarize(cell, arms):
    baseline = cell["exp192_score"]
    anchor_rows, original = cell["anchor_rows"], cell["exp192_labels"]
    a, b = cell["half_labels"]
    agreed = a == b
    assert sum(cell["anchor_counts"]) == len(original)
    result = {"anchor_counts": cell["anchor_counts"].tolist(), "agreed_query_count": int(agreed.sum()),
              "agreed_query_precision_pct": float(100 * np.mean(a[agreed] == np.flatnonzero(agreed))) if agreed.any() else None,
              "arms": {}}
    if "best_shared_rank" in cell:
        result["shared_queries"] = {str(k): int(np.sum(cell["best_shared_rank"] <= k)) for k, _ in TOPK_ARMS.values()}
    for arm in ("exp192", *arms):
        labels, score = cell[f"{arm}_labels"], cell[f"{arm}_score"]
        changed = labels != original
        result["arms"][arm] = dict(ocf=float(score.mean()), delta=float((score - baseline).mean()),
                                   anchor_precision_pct=float(100 * np.mean(labels == anchor_rows)),
                                   changed_labels=int(changed.sum()),
                                   new_label_correct=int((labels[changed] == anchor_rows[changed]).sum()),
                                   old_label_correct=int((original[changed] == anchor_rows[changed]).sum()))
    return result


def run_phase(phase, root, topk):
    assert str(base.DEV) == "mps", "EXP192 replay requires local Apple MPS"
    inner = phase == "inner"
    began = time.monotonic()
    out = root / f"f{replay.FOLD}"
    grid = TOPK_ARMS if topk else ARMS
    out.mkdir(parents=True, exist_ok=True)
    arms = tuple(grid) if inner else (json.loads((out / "INNER.json").read_text())["selected"],)
    ctx, kernel, util = base.fold_ctx(replay.FOLD), base.kernel_t2(replay.FOLD), replay.util_t2(replay.FOLD)
    H = base.tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    ink = ctx["pix"][ctx["ids"]].reshape(replay.G, 16, 4, 16, 4).mean((2, 4)).reshape(replay.G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = base.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    memo_path = out / "pairs.npz"
    seed = base.RUNS / "t2_shift_soft_pseudo" / f"f{replay.FOLD}/pairs.npz"
    if not seed.exists():
        seed = replay.OUT / "pairs.npz"
    memo = ExactPairOCFMemo(memo_path if memo_path.exists() else seed)
    memo.path = memo_path
    protocol = ("Source-fit separate two-repeat posteriors. A replacement must be present in both halves' top-k lists. Rank replacements by the mean log posterior gain over the native label. Require the configured mean gain and bound either half's log posterior loss at 0.50. Greedily accept nonconflicting edits. Tune k and minimum joint gain by mean exact PNG OCF on the six inner cells."
                if topk else "Source-fit separate two-repeat posteriors. Require exact top-1 agreement and each half to meet the log-odds threshold. Allocate nonconflicting replacements in descending minimum log odds. Select by mean exact OCF across six inner cells.")
    report = dict(fold=replay.FOLD, phase=phase, device=str(base.DEV), ALLOW_KAGGLE_SUBMIT=False,
                  tag="TRANSDUCTIVE", heldout=ctx["heldout_session"], halves=HALVES, threshold_grid=grid,
                  protocol=protocol + " Keep anchor rows, order, counts, one anchor per glyph per shift, EXP168 count refits, LDA fitting, fusion and four-repeat decoder fixed.", cells={})
    print(f"Fold {replay.FOLD}, {phase}, device {base.DEV}", flush=True)
    for mouse in base.MICE:
        xb = None
        for target in (range(3) if inner else (3,)):
            if xb is None and not (out / f"{mouse}_day{target}.npz").exists():
                xb = replay.InnerFeatures(mouse, ctx) if inner else base.X10Builder(mouse, ctx)
            cell = evaluate(xb, mouse, target, kernel, H, ink, util, memo, ctx, arms, out, topk)
            result = summarize(cell, arms)
            report["cells"][f"{mouse}_day{target}"] = result
            print(replay.FOLD, mouse, target, {a: (round(result["arms"][a]["delta"], 4), result["arms"][a]["changed_labels"]) for a in arms}, flush=True)
            replay.save_json(out / f"{phase.upper()}_progress.json", report)
        del xb
    report["mean_exact_gain"] = {a: float(np.mean([c["arms"][a]["delta"] for c in report["cells"].values()])) for a in arms}
    if topk:
        report["selected"] = max(arms, key=lambda a: (report["mean_exact_gain"][a], grid[a][1], -grid[a][0]))
    else:
        report["selected"] = max(arms, key=lambda a: (report["mean_exact_gain"][a], grid[a]))
    report["wall_s"] = time.monotonic() - began
    replay.save_json(out / f"{phase.upper()}.json", report)
    print(replay.FOLD, phase, report["selected"], report["mean_exact_gain"], flush=True)


def combined_report(root):
    folds, ids, delta = {}, [], []
    for fold in (0, 1):
        path = root / f"f{fold}"
        inner = json.loads((path / "INNER.json").read_text())
        outer = json.loads((path / "OUTER.json").read_text())
        assert len(inner["cells"]) == 6 and len(outer["cells"]) == 2
        arm = outer["selected"]
        assert arm == inner["selected"]
        scores = []
        spec = load_fold_ids(fold)
        with np.load(base.RUNS / "exp192_t2_window_tta" / f"f{fold}/outer_per_sample.npz") as archive:
            for mouse in base.MICE:
                d = read(path / f"{mouse}_day3.npz")
                ctrl, cand = d["exp192_score"], d[f"{arm}_score"]
                assert ctrl.shape == cand.shape == spec.seen.shape == (2408,)
                np.testing.assert_array_equal(ctrl, archive[f"tta_shift5_{mouse}"])
                scores.append((ctrl, cand))
                ids.append(spec.seen)
                delta.append(cand - ctrl)
        ctrl, cand = (np.concatenate(s) for s in zip(*scores))
        folds[str(fold)] = dict(heldout=spec.heldout_session, rows=len(ctrl), selected=arm,
                                inner_gains=inner["mean_exact_gain"], exp192=float(ctrl.mean()),
                                candidate=float(cand.mean()), delta=float((cand - ctrl).mean()),
                                paired_glyph=replay.zg(cand, ctrl, seed=22210 + fold),
                                exact_archive_parity=True, cells=outer["cells"])
    ids, delta = np.concatenate(ids), np.concatenate(delta)
    total, counts = np.bincount(ids, delta), np.bincount(ids)
    groups = np.flatnonzero(counts)
    draw = np.random.default_rng(22212).choice(groups, (2000, len(groups)))
    sampled = total[draw].sum(1) / counts[draw].sum(1)
    pooled = float(delta.mean())
    z = float(pooled / max(sampled.std(ddof=1), 1e-12))
    wins_both = all(f["delta"] > 0 for f in folds.values())
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, halves=HALVES, folds=folds, rows=len(delta), pooled_delta=pooled,
                  pooled_glyph_z=z, pooled_glyph_ci95=np.quantile(sampled, [0.025, 0.975]).tolist(),
                  wins_both_folds=wins_both, promotion_gate_pass=wins_both and pooled >= 0.30 and z >= 2.5)
    if root == TOPK_ROOT:
        report.update(topk_grid=TOPK_ARMS, half_max_log_loss=HALF_MAX_LOG_LOSS)
    replay.save_json(root / "REPORT.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("demo", "inner", "outer", "report"), required=True)
    parser.add_argument("--topk", action="store_true", help="Use soft agreement within both top-k lists")
    args = parser.parse_args()
    phase = args.phase
    root = TOPK_ROOT if args.topk else ROOT
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if phase == "report":
        combined_report(root)
    else:
        demo()
        if phase != "demo":
            run_phase(phase, root, args.topk)


if __name__ == "__main__":
    main()
