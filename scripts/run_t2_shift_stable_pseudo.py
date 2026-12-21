"""Test shift-stable LDA pseudo-labels against the shipped five-shift EXP192.

TRANSDUCTIVE, using only unlabeled target-day recordings for adaptation. Run
--phase inner for each fold before --phase outer. No public data or submission.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
import time

import numpy as np
import torch

from scripts import run_exp192_t2_window_tta as base
from siclink.exp121_core.common import MASTER, zg, util_t2
from siclink.ocf_bank import ExactPairOCFMemo
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths


SHIFTS = (-2, -1, 0, 1, 2)
THRESHOLDS = (4, 5)
FOLD = int(base.FOLD)
OUT = base.RUNS / "t2_shift_stable_pseudo" / f"f{FOLD}"
G = base.G
ARMS = ("exp192", *(f"stable{k}" for k in THRESHOLDS))


def save_json(path, value):
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def save_npz(path, **value):
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **value)
    tmp.replace(path)


class InnerFeatures(base.X10Builder):
    """Same EXP192 source transforms without opening the outer spike block."""

    def __init__(self, mouse, ctx):
        self.sess = ctx["train_sessions"]
        ids = ctx["ids"]
        spikes, bursts = zip(*(base.load_train(mouse, day) for day in self.sess))
        self.raw = [x[ids] for x in spikes]
        float_raw = [r.astype(np.float32) for r in self.raw]
        # The original Y9 builder takes four arrays but fits on its first three.
        # This duplicate occupies the unused evaluation slot only.
        self.bank = base.build_bank_Y9([*float_raw, float_raw[0]], [0, 1, 2], base.FIT_REPS)
        self.sw = self.bank["sqrt_w"].reshape(1, 1, self.bank["U"], 9).astype(np.float32)
        burst = [2 * np.sqrt(b[ids].astype(np.float32) + 0.375) for b in bursts]
        fit = np.concatenate([x[:, base.FIT_REPS] for x in burst], axis=1)
        mu, sd = fit.mean((0, 1)), np.maximum(fit.std((0, 1)), 0.05)
        z = (fit - mu) / sd
        half = fit.shape[1] // 2
        reliability = np.clip(base._corr_cols(z[:, :half].mean(1), z[:, half:].mean(1)), 0.01, 1.0)
        weight = (reliability ** 0.375).astype(np.float32)
        self.bpart = [((x - mu) / sd) * weight for x in burst]
        with np.load(MASTER / f"x10_f{FOLD}_{mouse}_r0123.npz") as store:
            self.X0 = [store[f"s{s}"].reshape(G, 4, -1) for s in range(3)]
        self.ref = np.mean([x.std((0, 1)) for x in self.X0], axis=0)
        self.uw = [base.unit_w_dead(base.split_half_reliability(x), 0.25) for x in float_raw]
        for s, shipped in enumerate(self.X0):
            np.testing.assert_allclose(self.x10(s, "shift", 0), shipped, atol=2e-3)


def choose_anchors(prob, labels, shift_labels, min_agreement):
    """Subset the average-logit teacher's MBR labels by cross-shift agreement."""
    votes = np.sum(shift_labels == labels, axis=0)
    confidence = prob.max(1)
    eligible = np.flatnonzero(votes >= min_agreement)
    order = eligible[np.argsort(-confidence[eligible], kind="stable")]
    _, first = np.unique(labels[order], return_index=True)
    rows = order[np.sort(first)[:int(base.RHO * len(labels))]]
    assert len(rows) >= 2
    return rows, labels[rows], votes


def matched_anchors(prob, labels, n):
    order = np.argsort(-prob.max(1), kind="stable")
    _, first = np.unique(labels[order], return_index=True)
    rows = order[np.sort(first)[:n]]
    assert len(rows) == n
    return rows, labels[rows]


def demo():
    from siclink.exp28_krr_assign.baseline import load_block

    block = load_block(load_paths().demo / "train/mice1/session1.npz", 134,
                       [(i, i + 1) for i in range(25)])
    raw = block["X"][:4].reshape(4, 1, 134, 25)
    shifted = base.transform(raw, "shift", -2)
    np.testing.assert_array_equal(shifted[..., :23], raw[..., 2:])
    assert not shifted[..., 23:].any()
    labels = np.arange(len(raw))
    prob = np.diag(np.linspace(0.5, 0.9, len(raw)))
    shift_labels = np.tile(labels, (5, 1))
    shift_labels[-1, -1] = 0
    rows4, labels4, _ = choose_anchors(prob, labels, shift_labels, 4)
    rows5, labels5, votes = choose_anchors(prob, labels, shift_labels, 5)
    assert np.all(votes[rows5] == 5) and set(rows4) != set(rows5)
    assert len(np.unique(labels4)) == len(np.unique(labels5)) == len(rows5)


def load_nets(mouse, width):
    nets = []
    for seed in base.r122.SEEDS:
        net = base.Metric(width, **{k: base.r122.HP[k] for k in ("p_unit", "gain_sd", "width", "p_res")}).to(base.DEV)
        ckpt = base.r122.CACHE / f"outer_{mouse}_s{seed}.pt"
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state"])
        nets.append(net.eval())
    return nets


def prepare_cell(xb, mouse, target, kernel, H, ink, util, *, native_terms=True, posterior_callback=None):
    """Replay the pre-LDA EXP168 stage and native EXP192 anchors for each shift."""
    src = [d for d in range(3) if d != target]
    inner = target < 3
    if inner:
        logits = np.load(MASTER / f"t2_inner_f{FOLD}_{mouse}_v{target}.npy")
        metric = torch.load(base.r122.CACHE / f"inner_{mouse}.pt", map_location="cpu",
                            weights_only=False)["Z"][target].to(base.DEV)
    else:
        with np.load(MASTER / f"t2_f{FOLD}_{mouse}.npz") as z:
            logits = z["L_base"]
        nets = load_nets(mouse, xb.bank["U"])
    logits = logits.astype(np.float32)
    inputs = list(xb.X0)
    inputs[target] = xb.x10(target, "shift", 0)
    xs = [base.tens((x / np.maximum(x.std((0, 1)), 1e-6) * xb.ref).astype(np.float32)) for x in inputs]
    gold = base.Cfg(xs, xb.uw[target], target, src, src, H)
    original = base.LdaDay(gold, kernel)
    original_counts = [x.sum(-1, dtype=np.float32) for x in xb.raw]
    feature_weights = base.tens(np.repeat(xb.uw[target].astype(np.float32), 10))
    lives, ldas, native, native_ocf_logits, predictions = [], [], [], [], []
    for shift in SHIFTS:
        cfg = copy(gold)
        lda = copy(original)
        counts = original_counts.copy()
        if shift:
            x = xb.x10(target, "shift", shift)
            x = (x / np.maximum(x.std((0, 1)), 1e-6) * xb.ref).astype(np.float32)
            cfg.Q = base.tens(x) * feature_weights
            lda.q = base.np_(cfg.Q.mean(1))
            counts[target] = base.transform(xb.raw[target], "shift", shift).sum(-1)
        lda_logits = cfg.lz()
        if inner:
            ship = base.fuse_t(base.tens(logits), metric, lda_logits, base.e168.G1, base.e168.G2).cpu().numpy()
        else:
            with torch.no_grad():
                residual = base.zrow(torch.stack([base.r122.resid(net, cfg, ink) for net in nets]).mean(0))
            ship = base.fuse_np(logits, residual.cpu().numpy(), lda_logits.cpu().numpy(), base.e168.G1, base.e168.G2)
        day = base.e168.Day(counts, src, target, kernel)
        live = base.e168.selftrain_L(day, ship, logits, util, *base.LIVE[1:])
        p, pred = base.e168.mbr(live, util)
        if posterior_callback is not None:
            posterior_callback(p)
        anchors = base.e168.pseudo(p, pred, base.RHO)
        if native_terms:
            native_ocf_logits.append(lda.z_st(*anchors, base.KAP))
        native.append(anchors)
        lives.append(live)
        ldas.append(lda)
        predictions.append(pred)
    return logits, lives, ldas, native, native_ocf_logits, np.stack(predictions)


def decode(logits, lives, terms, util):
    final = [live + base.ALPHA * base.add_evidence(logits, z, None) for live, z in zip(lives, terms)]
    return base.e168.mbr(np.mean(final, axis=0).astype(np.float32), util)[1]


def evaluate(xb, mouse, target, kernel, H, ink, util, reference, memo, ctx, selected):
    checkpoint = OUT / f"{mouse}_day{target}.npz"
    if checkpoint.exists():
        with np.load(checkpoint) as stored:
            result = {k: stored[k] for k in stored.files}
        score = result["exp192_score"]
        np.testing.assert_allclose(score if target == 3 else score.mean(), reference, rtol=0, atol=1e-4)
        return result
    logits, lives, ldas, native, native_terms, shift_pred = prepare_cell(xb, mouse, target, kernel, H, ink, util)
    teacher, teacher_pred = base.e168.mbr(np.mean(lives, axis=0).astype(np.float32), util)
    native_pred = decode(logits, lives, native_terms, util)
    native_scores = base.exact_png(ctx["ids"][native_pred], ctx["ids"], ctx["pix"], memo, n_workers=3)
    np.testing.assert_allclose(native_scores if target == 3 else native_scores.mean(), reference, rtol=0, atol=1e-4)
    del native_terms
    result = {"exp192_score": native_scores, "exp192_pred": native_pred,
              "exp192_anchor_rows": np.concatenate([p[0] for p in native]),
              "exp192_anchor_labels": np.concatenate([p[1] for p in native]),
              "exp192_anchor_counts": np.array([len(p[0]) for p in native])}
    thresholds = (int(selected[-1]),) if selected else THRESHOLDS
    anchor_sets = {}
    for threshold in thresholds:
        rows, labels, votes = choose_anchors(teacher, teacher_pred, shift_pred, threshold)
        anchor_sets[f"stable{threshold}"] = (rows, labels)
        if selected:
            anchor_sets["matched_confidence"] = matched_anchors(teacher, teacher_pred, len(rows))
    result["votes"] = votes
    for arm, (rows, labels) in anchor_sets.items():
        terms = [lda.z_st(rows, labels, base.KAP) for lda in ldas]
        pred = decode(logits, lives, terms, util)
        scores = base.exact_png(ctx["ids"][pred], ctx["ids"], ctx["pix"], memo, n_workers=3)
        result.update({f"{arm}_score": scores, f"{arm}_pred": pred,
                       f"{arm}_anchor_rows": rows, f"{arm}_anchor_labels": labels})
    assert all(result[f"{arm}_score"].shape == (2408,) for arm in ("exp192", *anchor_sets))
    save_npz(checkpoint, **result)
    return result


def summarize(cell, arm):
    score = cell[f"{arm}_score"]
    pred = cell[f"{arm}_pred"]
    rows, labels = cell[f"{arm}_anchor_rows"], cell[f"{arm}_anchor_labels"]
    fit_counts = cell.get(f"{arm}_anchor_counts", np.full(np.atleast_2d(rows).shape[0], rows.shape[-1]))
    return dict(ocf=float(score.mean()), delta=float((score - cell["exp192_score"]).mean()),
                exact_id_pct=float(100 * np.mean(pred == np.arange(G))),
                anchor_counts=fit_counts.tolist(),
                anchor_precision_pct=float(100 * np.mean(rows == labels)),
                changed=int(np.sum(pred != cell["exp192_pred"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("inner", "outer", "demo"), required=True)
    phase = parser.parse_args().phase
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    demo()
    if phase == "demo":
        return
    began = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    inner = phase == "inner"
    inner_path = OUT / "INNER.json"
    selected = None if inner else json.loads(inner_path.read_text())["selected"]
    ctx, kernel, util = base.fold_ctx(FOLD), base.kernel_t2(FOLD), util_t2(FOLD)
    cached = json.loads((base.OUT / "REPORT.json").read_text())
    saved_scores = None if inner else np.load(base.OUT / "outer_per_sample.npz")
    memo_path = OUT / "pairs.npz"
    seed = MASTER / f"memo_t2_f{FOLD}_run2b.npz"
    memo = ExactPairOCFMemo(memo_path if memo_path.exists() else seed)
    memo.path = memo_path
    H = base.tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    ink = ctx["pix"][ctx["ids"]].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = base.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    report = dict(fold=FOLD, phase=phase, device=str(base.DEV),
                  heldout_session=ctx["heldout_session"], inner_sessions=ctx["train_sessions"],
                  shifts_bins=SHIFTS, bin_ms=10, repeats=4, tag="TRANSDUCTIVE", ALLOW_KAGGLE_SUBMIT=False,
                  protocol="Compare EXP192 five-shift replay with LDA pseudo-labels decoded from mean pre-LDA logits. Require four or five of the five per-shift MBR predictions to agree with each pooled pseudo-label. Keep the EXP168 count refits, EXP192 source features, ridge, blend, MBR and shifts fixed. Same anchor set per variant, native two-way cross-fit. In outer, also compare same-count confidence-only anchors from the pooled teacher. Exact PNG OCF selects one agreement threshold across all six inner cells, ties favor five votes.",
                  cells={})
    arms = ARMS if inner else ("exp192", selected, "matched_confidence")
    print(f"Fold {FOLD}, phase {phase}, device {base.DEV}", flush=True)
    outer_pairs = []
    for mouse in base.MICE:
        xb = InnerFeatures(mouse, ctx) if inner else base.X10Builder(mouse, ctx)
        for target in (range(3) if inner else (3,)):
            reference = (cached["inner"]["scores"][f"tta_shift5|{mouse}|v{target}"] if inner
                         else saved_scores[f"tta_shift5_{mouse}"])
            cell = evaluate(xb, mouse, target, kernel, H, ink, util, reference, memo, ctx, selected)
            cell_report = {arm: summarize(cell, arm) for arm in arms}
            report["cells"][f"{mouse}_day{target}"] = cell_report
            print(FOLD, mouse, target, {arm: round(s["delta"], 4) for arm, s in cell_report.items()}, flush=True)
            if not inner:
                outer_pairs.append({arm: cell[f"{arm}_score"] for arm in arms})
            save_json(OUT / f"{phase.upper()}_progress.json", report)
        del xb
    report["mean_exact_gain"] = {arm: float(np.mean([c[arm]["delta"] for c in report["cells"].values()])) for arm in arms}
    if inner:
        report["selected"] = max(ARMS[1:], key=lambda a: (report["mean_exact_gain"][a], a))
    else:
        report["selected"] = selected
        report["rows"] = sum(len(c["exp192"]) for c in outer_pairs)
        assert report["rows"] == 2 * 2408
        control = np.concatenate([c["exp192"] for c in outer_pairs])
        report["paired_glyph_bootstrap"] = {
            a: zg(np.concatenate([c[a] for c in outer_pairs]), control, seed=21900 + FOLD) for a in arms[1:]
        }
    report["wall_s"] = time.monotonic() - began
    save_json(OUT / f"{phase.upper()}.json", report)
    print(FOLD, phase, report["selected"], report["mean_exact_gain"], flush=True)


if __name__ == "__main__":
    main()
