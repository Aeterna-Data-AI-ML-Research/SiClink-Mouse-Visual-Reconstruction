"""Fit a Task 2 anchor relabeler using disjoint repeat halves and EXP192 confidence."""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import run_t2_repeat_half_anchors as half
from scripts import run_t2_shift_stable_pseudo as replay
from siclink.exp95a_core.folds import load_fold_ids
from siclink.ocf_bank import ExactPairOCFMemo
from siclink.paths import ALLOW_KAGGLE_SUBMIT


base = replay.base
FOLD = replay.FOLD
ROOT = base.RUNS / "t2_learned_anchor_relabel"
OUT = ROOT / f"f{FOLD}"
CACHE = replay.MASTER.parent / "t2_learned_anchor_relabel" / f"f{FOLD}"
TOP_K = 20
THRESHOLDS = (0.02, 0.05, 0.10)
FEATURES = ("half_log_support_mean", "half_log_support_min", "half_log_support_gap", "shared_rank",
            "exp192_log_support", "exp192_native_log_support", "exp192_confidence", "exp192_margin",
            "exp192_shift_votes", "is_native")


def logprob(p):
    return np.log(np.maximum(p, 1e-12))


def make_examples(anchors, half_p, full_p, shift_pred):
    """One example per native label or shared top-k alternative, with no truth input."""
    top, rank = half.shared_candidates(half_p, min(TOP_K, len(half_p[0])))
    pa, pb = half_p
    slots, proposed = [], []
    offset = 0
    # Native examples precede all alternatives so their scores index directly by slot.
    native_features, other_features = [], []
    for (rows, labels), p in zip(anchors, full_p):
        candidates = top[rows]
        valid = (rank[rows] <= TOP_K) & (candidates != labels[:, None])
        # In the demo the candidate bank is smaller than TOP_K.
        valid &= rank[rows] <= top.shape[1]
        i, j = np.nonzero(valid)
        native_rank = np.where(candidates == labels[:, None], rank[rows], TOP_K + 1).min(1)
        peaks = np.partition(p[rows], -2, axis=1)[:, -2:]
        log_peaks = logprob(peaks)
        native_logp = logprob(p[rows, labels])

        def columns(slot, lab, r, is_native):
            q = rows[slot]
            a, b = logprob(pa[q, lab]), logprob(pb[q, lab])
            return np.column_stack(((a + b) / 2, np.minimum(a, b), np.abs(a - b), r,
                                    logprob(p[q, lab]), native_logp[slot], log_peaks[slot, 1],
                                    log_peaks[slot, 1] - log_peaks[slot, 0],
                                    np.mean(shift_pred[:, q] == lab, axis=0), np.full(len(q), is_native)))

        native_features.append(columns(np.arange(len(rows)), labels, native_rank, True))
        other_features.append(columns(i, candidates[i, j], rank[rows[i], j], False))
        slots.append(i + offset)
        proposed.append(candidates[i, j])
        offset += len(rows)
    features = np.concatenate([*native_features, *other_features]).astype(np.float32)
    assert features.shape[1] == len(FEATURES) and np.isfinite(features).all()
    return features, np.concatenate(slots), np.concatenate(proposed)


def apply_model(model, data, threshold):
    original = data["original"]
    probabilities = model.predict_proba(data["features"])[:, 1]
    slot, label = data["proposal_slot"], data["proposal_label"]
    gain = probabilities[len(original):] - probabilities[slot]
    order = np.flatnonzero(gain >= threshold)
    order = order[np.argsort(-gain[order], kind="stable")]
    shift_ids = np.repeat(np.arange(len(data["counts"])), data["counts"])
    ends = np.cumsum(data["counts"])[:-1]
    used = [set(chunk.tolist()) for chunk in np.split(original, ends)]
    result = original.copy()
    for i in order:
        s, lab = int(slot[i]), int(label[i])
        occupied = used[shift_ids[s]]
        if result[s] != original[s] or lab in occupied:
            continue
        occupied.remove(int(original[s]))
        occupied.add(lab)
        result[s] = lab
    assert all(len(np.unique(a)) == len(a) for a in np.split(result, ends))
    return result


def fit(cells):
    x, y, w = [], [], []
    for data in cells:
        rows = data["rows"]
        slots = np.concatenate([np.arange(len(rows)), data["proposal_slot"]])
        labels = np.concatenate([data["original"], data["proposal_label"]])
        x.append(data["features"])
        y.append(labels == rows[slots])
        w.append(1 / np.bincount(slots, minlength=len(rows))[slots])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=400))
    model.fit(np.concatenate(x), np.concatenate(y), logisticregression__sample_weight=np.concatenate(w))
    return model


def demo():
    half.demo()
    pa = np.array([[.50, .35, .10, .05], [.3, .4, .2, .1], [.1, .2, .3, .4], [.1, .1, .1, .7]])
    pb = pa.copy()
    pb[0] = [.05, .35, .10, .50]
    rows, labels = np.array([0, 1, 2]), np.array([2, 1, 3])
    features, slot, proposed = make_examples([(rows, labels)], (pa, pb), [pa], pa.argmax(1)[None])
    assert len(features) == len(rows) + len(slot) and np.all(proposed != labels[slot])
    data = dict(rows=rows, original=labels, proposal_slot=slot, proposal_label=proposed, features=features, counts=np.array([3]))
    model = fit([data])
    np.testing.assert_array_equal(apply_model(model, data, 1.0), labels)


def context():
    ctx, kernel, util = base.fold_ctx(FOLD), base.kernel_t2(FOLD), replay.util_t2(FOLD)
    H = base.tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    ink = ctx["pix"][ctx["ids"]].reshape(replay.G, 16, 4, 16, 4).mean((2, 4)).reshape(replay.G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = base.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    return ctx, kernel, util, H, ink


def prepare(xb, mouse, target, ctx, kernel, util, H, ink):
    """Replay frozen EXP192, and checkpoint the scores needed for exact OOF decoding."""
    old = half.read(replay.OUT / f"{mouse}_day{target}.npz")
    full = []
    logits, lives, ldas, anchors, native_terms, shift_pred = replay.prepare_cell(
        xb, mouse, target, kernel, H, ink, util, native_terms=target == 3, posterior_callback=full.append,
    )
    rows = np.concatenate([a[0] for a in anchors])
    labels = np.concatenate([a[1] for a in anchors])
    np.testing.assert_array_equal(rows, old["exp192_anchor_rows"].ravel())
    np.testing.assert_array_equal(labels, old["exp192_anchor_labels"].ravel())
    if target == 3:
        np.testing.assert_array_equal(replay.decode(logits, lives, native_terms, util), old["exp192_pred"])
    half_p = half.half_posteriors(xb, mouse, target, ctx["ids"], kernel, H)
    features, slots, proposed = make_examples(anchors, half_p, full, shift_pred)
    data = dict(rows=rows, original=labels, counts=np.array([len(a[0]) for a in anchors]),
                features=features, proposal_slot=slots, proposal_label=proposed,
                baseline_score=old["exp192_score"], baseline_pred=old["exp192_pred"])
    return data, (logits, lives, ldas)


def cache_replay(path, view):
    logits, lives, ldas = view
    # All are originally float32. Float64 is used only by the shipped LDA fit.
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, logits=logits, lives=np.stack(lives), q=np.stack([d.q.astype(np.float32) for d in ldas]),
             P=ldas[0].P.astype(np.float32), A=ldas[0].A.astype(np.float32))
    tmp.replace(path)


def cached_replay(path, kernel):
    # LdaDay's methods only need these properties once its original score is built.
    from copy import copy
    view = half.read(path)
    lda = base.LdaDay.__new__(base.LdaDay)
    lda.P, lda.A = view["P"].astype(np.float64), view["A"].astype(np.float64)
    lda.K, lda.lam = kernel["K_tt"].astype(np.float64), float(kernel["lam"])
    ldas = [copy(lda) for _ in view["q"]]
    for day, q in zip(ldas, view["q"]):
        day.q = q.astype(np.float64)
    return view["logits"], view["lives"], ldas


def evaluate(data, view, model, threshold, util, ctx, memo):
    labels = apply_model(model, data, threshold)
    changed = labels != data["original"]
    baseline = data["baseline_score"]
    if changed.any():
        logits, lives, ldas = view
        ends = np.cumsum(data["counts"])[:-1]
        terms = [d.z_st(r, lab, base.KAP) for d, r, lab in zip(ldas, np.split(data["rows"], ends), np.split(labels, ends))]
        pred = replay.decode(logits, lives, terms, util)
        scores = base.exact_png(ctx["ids"][pred], ctx["ids"], ctx["pix"], memo, n_workers=3)
    else:
        pred, scores = data["baseline_pred"], baseline
    assert len(scores) == 2408
    slots = data["proposal_slot"]
    available = (data["proposal_label"] == data["rows"][slots]) & (data["original"][slots] != data["rows"][slots])
    result = dict(anchors=int(len(labels)), changed_labels=int(changed.sum()),
                  old_correct=int(np.sum(data["original"] == data["rows"])),
                  new_correct=int(np.sum(labels == data["rows"])),
                  wrong_anchors_with_true_alternative=int(len(np.unique(slots[available]))),
                  corrected=int(np.sum(changed & (labels == data["rows"]))),
                  lost_correct=int(np.sum(changed & (data["original"] == data["rows"]))),
                  exp192=float(baseline.mean()), ocf=float(scores.mean()), delta=float((scores - baseline).mean()))
    return result, scores, pred, labels


def memo_for_fold():
    path = OUT / "pairs.npz"
    candidates = [path, half.TOPK_ROOT / f"f{FOLD}/pairs.npz", replay.OUT / "pairs.npz"]
    memo = ExactPairOCFMemo(next(p for p in candidates if p.exists()))
    memo.path = path
    return memo


def prepare_inner():
    ctx, kernel, util, H, ink = context()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    for mouse in base.MICE:
        xb = None
        for day in range(3):
            stem = f"{mouse}_day{day}"
            meta, view = CACHE / f"{stem}.npz", CACHE / f"{stem}_decode.npz"
            if meta.exists() and view.exists():
                continue
            if xb is None:
                xb = replay.InnerFeatures(mouse, ctx)
            data, inputs = prepare(xb, mouse, day, ctx, kernel, util, H, ink)
            cache_replay(view, inputs)
            replay.save_npz(meta, **data)
            print(FOLD, "prepared", stem, len(data["proposal_slot"]), "alternatives", flush=True)
            del data, inputs
        del xb


def tune_inner():
    ctx, kernel, util, _, _ = context()
    memo = memo_for_fold()
    data = {(m, d): half.read(CACHE / f"{m}_day{d}.npz") for m in base.MICE for d in range(3)}
    cells = {}
    for validation_day in range(3):
        model = fit([v for (_, day), v in data.items() if day != validation_day])
        for mouse in base.MICE:
            stem = f"{mouse}_day{validation_day}"
            path = OUT / f"{stem}_oof.json"
            if path.exists():
                cells[stem] = json.loads(path.read_text())
                continue
            view = cached_replay(CACHE / f"{stem}_decode.npz", kernel)
            result = {str(t): evaluate(data[mouse, validation_day], view, model, t, util, ctx, memo)[0] for t in THRESHOLDS}
            replay.save_json(path, result)
            cells[stem] = result
            print(FOLD, "inner OOF", stem, {t: round(v["delta"], 4) for t, v in result.items()}, flush=True)
            del view
    assert len(cells) == 6
    means = {str(t): float(np.mean([d[str(t)]["delta"] for d in cells.values()])) for t in THRESHOLDS}
    threshold = max(THRESHOLDS, key=lambda t: (means[str(t)], t))
    final_model = fit(list(data.values()))
    model_tmp = OUT / "model.partial.joblib"
    joblib.dump(final_model, model_tmp)
    model_tmp.replace(OUT / "model.joblib")
    replay.save_json(OUT / "INNER.json", dict(selected=threshold, thresholds=THRESHOLDS, mean_exact_gain=means,
                                              cells=cells, feature_names=FEATURES))
    print(FOLD, "inner locked", threshold, means, flush=True)


def outer():
    ctx, kernel, util, H, ink = context()
    threshold = json.loads((OUT / "INNER.json").read_text())["selected"]
    model = joblib.load(OUT / "model.joblib")
    memo = memo_for_fold()
    for mouse in base.MICE:
        path = OUT / f"{mouse}.npz"
        stat_path = OUT / f"{mouse}.json"
        if path.exists() and stat_path.exists():
            continue
        xb = base.X10Builder(mouse, ctx)
        data, view = prepare(xb, mouse, 3, ctx, kernel, util, H, ink)
        stats, score, pred, labels = evaluate(data, view, model, threshold, util, ctx, memo)
        replay.save_npz(path, baseline_score=data["baseline_score"], baseline_pred=data["baseline_pred"],
                        candidate_score=score, candidate_pred=pred, rows=data["rows"], counts=data["counts"],
                        original=data["original"], labels=labels)
        replay.save_json(stat_path, stats)
        print(FOLD, mouse, "outer", stats, flush=True)
        del data, view, xb


def report():
    folds, residuals, ids = {}, [], []
    for fold in (0, 1):
        out = ROOT / f"f{fold}"
        inner = json.loads((out / "INNER.json").read_text())
        spec = load_fold_ids(fold)
        cells, vectors = {}, []
        with np.load(base.RUNS / "exp192_t2_window_tta" / f"f{fold}/outer_per_sample.npz") as archive:
            for mouse in base.MICE:
                data, stats = half.read(out / f"{mouse}.npz"), json.loads((out / f"{mouse}.json").read_text())
                baseline, score = data["baseline_score"], data["candidate_score"]
                np.testing.assert_array_equal(baseline, archive[f"tta_shift5_{mouse}"])
                assert baseline.shape == score.shape == spec.seen.shape == (2408,)
                assert len(data["rows"]) == len(data["labels"]) == int(data["counts"].sum())
                cells[mouse] = dict(**stats, exp192_anchor_precision_pct=100 * stats["old_correct"] / stats["anchors"],
                                    learned_anchor_precision_pct=100 * stats["new_correct"] / stats["anchors"],
                                    anchor_counts=data["counts"].tolist())
                ids.append(spec.seen)
                residuals.append(score - baseline)
                vectors.append((baseline, score))
        a, b = (np.concatenate(s) for s in zip(*vectors))
        folds[str(fold)] = dict(heldout=spec.heldout_session, rows=len(a), selected=inner["selected"],
                                inner_gains=inner["mean_exact_gain"], exp192=float(a.mean()), learned=float(b.mean()),
                                delta=float((b - a).mean()), exact_archive_parity=True, mice=cells)
    ids, delta = np.concatenate(ids), np.concatenate(residuals)
    total, counts = np.bincount(ids, delta), np.bincount(ids)
    draw = np.random.default_rng(22217).choice(np.flatnonzero(counts), (2000, np.count_nonzero(counts)))
    bootstrap = total[draw].sum(1) / counts[draw].sum(1)
    summary = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, tag="TRANSDUCTIVE", folds=folds, rows=len(delta),
                   pooled_delta=float(delta.mean()), pooled_ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                   wins_both_folds=all(result["delta"] > 0 for result in folds.values()),
                   protocol="Fixed native EXP192 LDA rows, order and counts. Regularized logistic candidate correctness model on native labels and shared top-20 labels from independent repeat halves. Use EXP192 four-repeat pre-LDA posterior confidence and shift agreement. Calibrate the replacement threshold by exact OCF on inner-day-out predictions, retrain on all six inner cells, then evaluate frozen on each outer day. Enforce one label per glyph per shift.")
    replay.save_json(ROOT / "REPORT.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("demo", "prepare", "tune", "outer", "report"), required=True)
    action = parser.parse_args().phase
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if action in ("prepare", "outer"):
        assert str(base.DEV) == "mps", "Exact EXP192 replay requires local Apple MPS"
    {"demo": demo, "prepare": prepare_inner, "tune": tune_inner, "outer": outer, "report": report}[action]()


if __name__ == "__main__":
    main()
