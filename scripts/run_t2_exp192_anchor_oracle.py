"""Diagnostic Task 2 LDA oracle on EXP192's exact per-shift anchor rows."""
import argparse
import json

import numpy as np
import torch

from scripts import run_t2_shift_stable_pseudo as replay
from siclink.exp95a_core.folds import load_fold_ids
from siclink.ocf_bank import ExactPairOCFMemo
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT


base = replay.base
ROOT = base.RUNS / "t2_exp192_anchor_oracle"
OUT = ROOT / f"f{replay.FOLD}"


def read(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def run_fold():
    assert str(base.DEV) == "mps", "Exact EXP192 replay requires local Apple MPS"
    fold = replay.FOLD
    ctx, kernel, util = base.fold_ctx(fold), base.kernel_t2(fold), replay.util_t2(fold)
    ids = ctx["ids"]
    H = base.tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    ink = ctx["pix"][ids].reshape(replay.G, 16, 4, 16, 4).mean((2, 4)).reshape(replay.G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = base.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    OUT.mkdir(parents=True, exist_ok=True)
    memo_path = OUT / "pairs.npz"
    seed = base.RUNS / "t2_shift_soft_pseudo" / f"f{fold}/pairs.npz"
    if not seed.exists():
        seed = replay.OUT / "pairs.npz"
    memo = ExactPairOCFMemo(memo_path if memo_path.exists() else seed)
    memo.path = memo_path
    archive = read(base.OUT / "outer_per_sample.npz")
    print(f"Fold {fold}, {ctx['heldout_session']}, device {base.DEV}", flush=True)
    for mouse in base.MICE:
        path = OUT / f"{mouse}.npz"
        if path.exists():
            continue
        native = read(replay.OUT / f"{mouse}_day3.npz")
        # Task 2's canonical validation query order, checked against the original
        # evaluation truth for the same fold and mouse before revealing labels.
        with np.load(base.RUNS / "exp50_reliable_time" / f"t2_0.75_f{fold}_{mouse}.npz") as z:
            truth = z["truth"]
        np.testing.assert_array_equal(truth, ids)
        true_labels = np.arange(len(ids))
        xb = base.X10Builder(mouse, ctx)
        logits, lives, ldas, anchors, native_terms, _ = replay.prepare_cell(xb, mouse, 3, kernel, H, ink, util)
        rows = np.concatenate([a[0] for a in anchors])
        pseudo = np.concatenate([a[1] for a in anchors])
        counts = [len(r) for r, _ in anchors]
        np.testing.assert_array_equal(rows, native["exp192_anchor_rows"].ravel())
        np.testing.assert_array_equal(pseudo, native["exp192_anchor_labels"].ravel())
        ctrl_pred = replay.decode(logits, lives, native_terms, util)
        np.testing.assert_array_equal(ctrl_pred, native["exp192_pred"])
        ctrl = base.exact_png(ids[ctrl_pred], truth, ctx["pix"], memo, n_workers=3)
        np.testing.assert_array_equal(ctrl, archive[f"tta_shift5_{mouse}"])
        del native_terms
        oracle_terms = [lda.z_st(r, true_labels[r], base.KAP) for lda, (r, _) in zip(ldas, anchors)]
        oracle_pred = replay.decode(logits, lives, oracle_terms, util)
        oracle = base.exact_png(ids[oracle_pred], truth, ctx["pix"], memo, n_workers=3)
        assert ctrl.shape == oracle.shape == (2408,)
        replay.save_npz(path, truth=truth, baseline_score=ctrl, oracle_score=oracle, baseline_pred=ctrl_pred,
                        oracle_pred=oracle_pred, anchor_rows=rows, pseudo_labels=pseudo, anchor_counts=np.array(counts))
        print(f"{mouse}: {ctrl.mean():.4f} -> {oracle.mean():.4f}, Δ {(oracle - ctrl).mean():+.4f}", flush=True)
        del xb, ldas, lives, oracle_terms


def metrics(ctrl, oracle):
    return dict(rows=len(ctrl), exp192=float(ctrl.mean()), oracle=float(oracle.mean()),
                delta=float((oracle - ctrl).mean()))


def summarize():
    folds, ids_all, delta_all, never_anchored = {}, [], [], []
    for fold in (0, 1):
        spec = load_fold_ids(fold)
        mice, scores = {}, []
        archive = read(base.RUNS / "exp192_t2_window_tta" / f"f{fold}/outer_per_sample.npz")
        for mouse in base.MICE:
            d = read(ROOT / f"f{fold}/{mouse}.npz")
            ctrl, oracle = d["baseline_score"], d["oracle_score"]
            np.testing.assert_array_equal(d["truth"], spec.seen)
            np.testing.assert_array_equal(ctrl, archive[f"tta_shift5_{mouse}"])
            assert ctrl.shape == oracle.shape == spec.seen.shape == (2408,)
            scores.append((ctrl, oracle))
            outside = np.ones(len(ctrl), dtype=bool)
            outside[d["anchor_rows"]] = False
            never_anchored.append((ctrl[outside], oracle[outside]))
            matches = d["anchor_rows"] == d["pseudo_labels"]
            splits = np.cumsum(d["anchor_counts"])[:-1]
            mice[mouse] = dict(**metrics(ctrl, oracle), baseline_parity=True,
                              anchor_counts=d["anchor_counts"].tolist(),
                              pseudo_label_accuracy=[float(x.mean()) for x in np.split(matches, splits)],
                              changed=int(np.sum(d["baseline_pred"] != d["oracle_pred"])),
                              never_anchored=metrics(ctrl[outside], oracle[outside]),
                              paired=paired_sample_bootstrap_z(oracle, ctrl, seed=19220 + fold))
            ids_all.append(spec.seen)
            delta_all.append(oracle - ctrl)
        ctrl, oracle = (np.concatenate(s) for s in zip(*scores))
        folds[str(fold)] = dict(heldout_session=spec.heldout_session, **metrics(ctrl, oracle), mice=mice,
                                paired_glyph=replay.zg(oracle, ctrl, seed=19220 + fold))
    ids, delta = np.concatenate(ids_all), np.concatenate(delta_all)
    total, n = np.bincount(ids, delta), np.bincount(ids)
    glyphs = np.flatnonzero(n)
    draw = np.random.default_rng(19222).choice(glyphs, (2000, len(glyphs)))
    bootstrap = total[draw].sum(1) / n[draw].sum(1)
    report = dict(ALLOW_KAGGLE_SUBMIT=False, diagnostic_only=True, exp192_locked=True,
                  protocol="Supply true class labels for the identical ordered EXP192 LDA anchor rows separately in each of the five shifts. Keep anchor counts, the alternating cross-fit splits, source models, EXP168 count adaptation, ridge, fusion and MBR fixed. Whole-fold exact PNG OCF, with a separate summary for queries that never appear as anchors in any of the five shifts.",
                  folds=folds, rows=len(delta), pooled_delta=float(delta.mean()),
                  pooled_glyph_ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                  never_anchored=metrics(*(np.concatenate(s) for s in zip(*never_anchored))))
    replay.save_json(ROOT / "REPORT.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.report:
        summarize()
    else:
        replay.demo()
        run_fold()


if __name__ == "__main__":
    main()
