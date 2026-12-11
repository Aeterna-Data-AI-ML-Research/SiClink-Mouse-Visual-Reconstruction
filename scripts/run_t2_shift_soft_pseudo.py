"""Task 2 EXP192 with positive agreement weights on the original LDA anchors."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from scipy.linalg import solve

from scripts import run_t2_shift_stable_pseudo as replay
from siclink.exp95a_core.folds import load_fold_ids
from siclink.ocf_bank import ExactPairOCFMemo
from siclink.paths import ALLOW_KAGGLE_SUBMIT


base = replay.base
FOLD = replay.FOLD
ROOT = base.RUNS / "t2_shift_soft_pseudo"
OUT = ROOT / f"f{FOLD}"
STRENGTHS = (0.25, 0.50, 0.75)
ARMS = {f"soft_{strength:.2f}": strength for strength in STRENGTHS}


def anchor_weights(votes, strength):
    return 1.0 - strength * (len(replay.SHIFTS) - votes) / (len(replay.SHIFTS) - 1)


def weighted_templates(day, rows, labels, weights):
    # Mean-one weights preserve the ridge scale separately in each cross-fit.
    weights = weights / weights.mean()
    residual = day.q[rows] - day.P[labels]
    mean = np.average(residual, weights=weights, axis=0)
    system = day.K[np.ix_(labels, labels)]
    system.flat[::len(labels) + 1] += (day.lam * base.KAP) / weights
    coefficients = solve(system, residual - mean, assume_a="pos", check_finite=False)
    return day.P + day.K[:, labels] @ coefficients + mean


def weighted_lda(day, rows, labels, weights):
    """Same alternating cross-fit as EXP192, with a weighted intercept and ridge."""
    assert len(rows) == len(labels) == len(weights) and np.all(weights > 0)
    full = weighted_templates(day, rows, labels, weights)
    logits = day.logits(day.q, full)
    half = np.arange(len(rows)) % 2 == 0
    for held in (half, ~half):
        fit = ~held
        templates = weighted_templates(day, rows[fit], labels[fit], weights[fit])
        logits[rows[held]] = day.logits(day.q[rows[held]], templates)
    return base.e182.zrow(logits).astype(np.float32)


def demo():
    replay.demo()
    from siclink.exp28_krr_assign.baseline import load_block
    from siclink.paths import load_paths

    block = load_block(load_paths().demo / "train/mice1/session1.npz", 134,
                       [(i, i + 1) for i in range(25)])
    x = block["X"].reshape(4, 134, 25).sum((1,))[:, :7].astype(np.float64)
    cfg = type("DemoCfg", (), {"P": (x + 1) / 2, "A": np.eye(7), "Q": x[:, None]})()
    similarity = np.exp(-((x[:, None] - x[None, :]) ** 2).sum(-1) / 16)
    day = base.LdaDay(cfg, {"K_tt": similarity, "lam": 0.3})
    rows = np.arange(len(x))
    np.testing.assert_allclose(weighted_lda(day, rows, rows, np.ones(len(rows))),
                               day.z_st(rows, rows, base.KAP), atol=1e-6, rtol=0)
    np.testing.assert_allclose(anchor_weights(np.arange(1, 6), 0.75), [0.25, 0.4375, 0.625, 0.8125, 1.0])


def read_npz(path):
    with np.load(path) as stored:
        return {k: stored[k] for k in stored.files}


def evaluate(xb, mouse, target, kernel, H, ink, util, memo, ctx, arms):
    name = f"{mouse}_day{target}.npz"
    path = OUT / name
    if path.exists():
        cell = read_npz(path)
        assert all(f"{arm}_pred" in cell for arm in arms)
        return cell
    old = read_npz(replay.OUT / name)
    logits, lives, ldas, anchors, _, shift_pred = replay.prepare_cell(
        xb, mouse, target, kernel, H, ink, util, native_terms=False,
    )
    # The replay was checked against the original archived scores in the prior
    # experiment. Verify that each native anchor list is still byte-identical.
    np.testing.assert_array_equal(np.concatenate([a[0] for a in anchors]), old["exp192_anchor_rows"].ravel())
    np.testing.assert_array_equal(np.concatenate([a[1] for a in anchors]), old["exp192_anchor_labels"].ravel())
    votes = [np.sum(shift_pred[:, rows] == labels, axis=0) for rows, labels in anchors]
    assert all(np.all(v >= 1) for v in votes)
    cell = {k: old[k] for k in ("exp192_score", "exp192_pred")}
    cell["anchor_rows"] = np.concatenate([a[0] for a in anchors])
    cell["anchor_labels"] = np.concatenate([a[1] for a in anchors])
    cell["anchor_counts"] = np.array([len(a[0]) for a in anchors])
    cell["votes"] = np.concatenate(votes)
    if target == 3:
        unweighted = [weighted_lda(lda, rows, labels, np.ones(len(rows))) for lda, (rows, labels) in zip(ldas, anchors)]
        np.testing.assert_array_equal(replay.decode(logits, lives, unweighted, util), cell["exp192_pred"])
    for arm in arms:
        weights = [anchor_weights(v, ARMS[arm]) for v in votes]
        terms = [weighted_lda(lda, *a, w) for lda, a, w in zip(ldas, anchors, weights)]
        pred = replay.decode(logits, lives, terms, util)
        score = base.exact_png(ctx["ids"][pred], ctx["ids"], ctx["pix"], memo, n_workers=3)
        assert score.shape == (2408,)
        cell.update({f"{arm}_pred": pred, f"{arm}_score": score})
    replay.save_npz(path, **cell)
    return cell


def summarize(cell, arms):
    control = cell["exp192_score"]
    truth_anchor = cell["anchor_rows"] == cell["anchor_labels"]
    boundaries = np.cumsum(cell["anchor_counts"])[:-1]
    out = {"anchor_counts": cell["anchor_counts"].tolist(),
           "agreement_counts": np.bincount(cell["votes"], minlength=6)[1:].tolist(), "arms": {}}
    for arm in ("exp192", *arms):
        strength = ARMS.get(arm, 0.0)
        weight = anchor_weights(cell["votes"], strength)
        precision = np.average(truth_anchor, weights=weight)
        ess = [float(w.sum() ** 2 / (w @ w)) for w in np.split(weight, boundaries)]
        score = cell[f"{arm}_score"]
        pred = cell[f"{arm}_pred"]
        out["arms"][arm] = dict(ocf=float(score.mean()), delta=float((score - control).mean()),
                                exact_id_pct=float(100 * np.mean(pred == np.arange(replay.G))),
                                weighted_anchor_precision_pct=float(100 * precision),
                                effective_anchors=ess, changed=int(np.sum(pred != cell["exp192_pred"])))
    return out


def run_phase(phase):
    assert str(base.DEV) == "mps", "EXP192 replay parity requires local Apple MPS"
    inner = phase == "inner"
    OUT.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    arms = tuple(ARMS) if inner else (json.loads((OUT / "INNER.json").read_text())["selected"],)
    ctx, kernel, util = base.fold_ctx(FOLD), base.kernel_t2(FOLD), replay.util_t2(FOLD)
    H = base.tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    ink = ctx["pix"][ctx["ids"]].reshape(replay.G, 16, 4, 16, 4).mean((2, 4)).reshape(replay.G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = base.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    memo_path = OUT / "pairs.npz"
    memo = ExactPairOCFMemo(memo_path if memo_path.exists() else replay.OUT / "pairs.npz")
    memo.path = memo_path
    report = dict(fold=FOLD, phase=phase, device=str(base.DEV), ALLOW_KAGGLE_SUBMIT=False, tag="TRANSDUCTIVE",
                  heldout_session=ctx["heldout_session"], inner_sessions=ctx["train_sessions"], strengths=STRENGTHS,
                  shifts_bins=replay.SHIFTS, bin_ms=10, repeats=4,
                  protocol="Keep all native EXP192 LDA anchors by shift, with the same labels, order, and cross-fit splits. Vote on each anchor's own label across the five pre-LDA MBR decodes. Raw weight = 1 - strength*(5 - votes)/4; normalize mean weight to one within every ridge fit. Leave count self-training, LDA precision, fusion, and final decoder fixed. Select strength by mean exact OCF over the six inner cells, preferring weaker strength on ties. Score the selected nonzero setting on both complete outer folds even if the inner gain is negative.",
                  cells={})
    print(f"Fold {FOLD}, {phase}, {base.DEV}", flush=True)
    for mouse in base.MICE:
        xb = None
        for target in (range(3) if inner else (3,)):
            if xb is None and not (OUT / f"{mouse}_day{target}.npz").exists():
                xb = replay.InnerFeatures(mouse, ctx) if inner else base.X10Builder(mouse, ctx)
            cell = evaluate(xb, mouse, target, kernel, H, ink, util, memo, ctx, arms)
            result = summarize(cell, arms)
            report["cells"][f"{mouse}_day{target}"] = result
            print(FOLD, mouse, target, {a: round(result["arms"][a]["delta"], 4) for a in arms}, flush=True)
            replay.save_json(OUT / f"{phase.upper()}_progress.json", report)
        del xb
    report["mean_exact_gain"] = {a: float(np.mean([c["arms"][a]["delta"] for c in report["cells"].values()])) for a in arms}
    report["selected"] = max(arms, key=lambda a: (report["mean_exact_gain"][a], -ARMS[a]))
    report["wall_s"] = time.monotonic() - began
    replay.save_json(OUT / f"{phase.upper()}.json", report)
    print(FOLD, phase, report["selected"], report["mean_exact_gain"], flush=True)


def combined_report():
    folds, indices, differences = {}, [], []
    for fold in range(2):
        path = ROOT / f"f{fold}"
        inner = json.loads((path / "INNER.json").read_text())
        outer = json.loads((path / "OUTER.json").read_text())
        assert len(inner["cells"]) == 6 and len(outer["cells"]) == 2
        arm = inner["selected"]
        assert arm == outer["selected"]
        ids = load_fold_ids(fold).seen
        parity = {}
        a, b = [], []
        with np.load(base.RUNS / "exp192_t2_window_tta" / f"f{fold}/outer_per_sample.npz") as archive:
            for mouse in base.MICE:
                data = read_npz(path / f"{mouse}_day3.npz")
                cand, ctrl = data[f"{arm}_score"], data["exp192_score"]
                assert cand.shape == ctrl.shape == ids.shape == (2408,)
                np.testing.assert_array_equal(ctrl, archive[f"tta_shift5_{mouse}"])
                parity[mouse] = True
                a.append(cand)
                b.append(ctrl)
                differences.append(cand - ctrl)
                indices.append(ids)
        cand, ctrl = np.concatenate(a), np.concatenate(b)
        folds[str(fold)] = dict(heldout=outer["heldout_session"], chosen_strength=ARMS[arm], rows=len(ctrl),
                                inner_gains=inner["mean_exact_gain"], exp192=float(ctrl.mean()),
                                candidate=float(cand.mean()), delta=float((cand - ctrl).mean()),
                                bootstrap=replay.zg(cand, ctrl, seed=22000 + fold),
                                exact_archive_parity=parity, cells=outer["cells"])
    indices, diffs = np.concatenate(indices), np.concatenate(differences)
    total, n = np.bincount(indices, diffs), np.bincount(indices)
    glyphs = np.flatnonzero(n)
    samples = np.random.default_rng(22003).choice(glyphs, size=(2000, len(glyphs)))
    bootstrap = total[samples].sum(1) / n[samples].sum(1)
    delta = float(diffs.mean())
    z = float(delta / max(bootstrap.std(ddof=1), 1e-12))
    wins_both = all(f["delta"] > 0 for f in folds.values())
    report = dict(ALLOW_KAGGLE_SUBMIT=False, folds=folds, rows=len(diffs), pooled_delta=delta,
                  pooled_glyph_z=z, pooled_glyph_ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                  wins_both_folds=wins_both, promotion_gate_pass=wins_both and delta >= 0.30 and z >= 2.5)
    replay.save_json(ROOT / "REPORT.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("demo", "inner", "outer", "report"), required=True)
    phase = parser.parse_args().phase
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if phase == "report":
        combined_report()
    else:
        demo()
        if phase != "demo":
            run_phase(phase)


if __name__ == "__main__":
    main()
