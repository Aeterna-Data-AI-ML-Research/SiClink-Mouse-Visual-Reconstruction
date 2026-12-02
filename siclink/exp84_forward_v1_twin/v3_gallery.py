"""Load/build Task1 gallery bundles (f0 discovery + f4/f5 confirmation) with exp83 logits."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.exp32_expected_ocf import posterior
from scripts.exp56_render_eval import (
    SpatialEvidence,
    estimates,
    latency_features,
    make_kernel,
    pair_utility_matrix,
    read_recording,
    refine_unseen,
    rich_features,
    spatial_operators,
)
from scripts.exp56_render_transfer import sources
from scripts.exp79_font_raster import render
from siclink.paths import ALLOW_KAGGLE_SUBMIT
from siclink.validation import make_fold_splits

assert ALLOW_KAGGLE_SUBMIT is False


def forest_path(runs: Path, fold: int) -> Path:
    if fold >= 4:
        p = runs / "exp44_unseen_utility" / f"forest_f{fold}.npz"
    else:
        p = runs / "exp40_expected_utility" / f"forest_f{fold}.npz"
    assert p.exists(), p
    return p


def unseen_ids(images: np.ndarray, fold: int) -> np.ndarray:
    groups = [s.unseen_targets for s in make_fold_splits(images, seed=0)] + sources(images)
    return np.asarray(groups[fold], np.int64)


def load_or_build_gallery(
    fold: int,
    *,
    root: Path,
    runs: Path,
    cache_dir: Path,
    images: np.ndarray,
    codes: np.ndarray,
    config: tuple,
) -> dict:
    """Return bundle with logits/truth/choice_exp79/util/rendered; cache under cache_dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"cache_decode_f{fold}.npz"
    unseen = unseen_ids(images, fold)
    ids = np.setdiff1d(np.arange(len(images)), unseen)
    assert len(unseen) == 340 and len(ids) == 2408
    pix = np.uint8(images >= 128) * 255
    rendered = np.uint8(render(codes[unseen], config) >= 128) * 255

    # published render bank for util (f4/f5 use exp56 published strip; f0–f3 use rendered)
    if fold >= 4:
        with np.load(runs / "exp56_render_transfer" / "rendered.npz") as z:
            rend_pub = z["published"][(fold - 4) * 340 : (fold - 3) * 340]
    else:
        rend_pub = rendered
    with np.load(forest_path(runs, fold)) as z:
        util = pair_utility_matrix(rend_pub, dict(z))

    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {
            "fold": fold,
            "unseen": unseen,
            "ids": ids,
            "pix": pix,
            "rendered": rendered,
            "util": util,
            "logits": z["logits"],
            "truth": z["truth"],
            "choice_exp79": z["choice_exp79"],
            "msi": z["msi"],
        }

    print(f"[gallery] building cache f{fold}…", flush=True)
    bank = np.concatenate([pix, rend_pub])
    unknown = np.arange(len(pix), len(bank))
    xy = bank.astype("f") / 255
    kernel = make_kernel(rich_features(xy), ids, unknown)
    ops = spatial_operators(xy, ids, unknown, kernel)
    entries = json.loads((root / "catalog.json").read_text())["blocks"]

    logits_all, truth_all, choice_all, msi = [], [], [], []
    for mi, mouse in enumerate(("mice1", "mice2")):
        raw = [
            read_recording(
                root,
                next(
                    e
                    for e in entries
                    if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, f"session{d}")
                ),
            )[0]
            for d in range(1, 5)
        ]
        tr = [x[ids] for x in raw]
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in tr]
        ords = [np.random.default_rng(3200 + 100 * fold + 10 * mi + i).permutation(340) for i in range(4)]
        truth_g = unseen[np.stack(ords)]
        queries = [x[t] for x, t in zip(raw, truth_g)]
        fit = [latency_features(x, p) for x, p in zip(tr, profiles)]
        q = [latency_features(x, p) for x, p in zip(queries, profiles)]
        r, w, _ = estimates(fit, kernel, None)
        model = SpatialEvidence(fit, kernel, ops)
        aux = [model.score(x, i, w[i], True) for i, x in enumerate(q)]
        _, ls = refine_unseen([x.sum(1) for x in q], r, w, aux, 4, True)
        for si, (logit, ord_row) in enumerate(zip(ls, ords)):
            p = posterior(logit, 0.22)
            ch = (p @ util.T).argmax(1)
            logits_all.append(np.asarray(logit, np.float32))
            truth_all.append(np.asarray(ord_row, np.int64))
            choice_all.append(ch.astype(np.int64))
            msi.append((mi, si))

    logits = np.stack(logits_all)
    truth = np.stack(truth_all)
    choice = np.stack(choice_all)
    msi_a = np.asarray(msi, np.int64)

    # Cross-check published preds when available (f4/f5 exp56; f0–f3 exp44)
    for mi, mouse in enumerate(("mice1", "mice2")):
        if fold >= 4:
            pub = runs / "exp56_render_transfer" / f"published_f{fold}_{mouse}.npz"
        else:
            pub = runs / "exp44_unseen_utility" / f"t0.22_f{fold}_{mouse}.npz"
        if pub.exists():
            with np.load(pub) as z:
                pred = z["pred"]
                if fold < 4:
                    lookup = {int(g): i for i, g in enumerate(unseen)}
                    pred_local = np.array([lookup[int(c)] for c in pred], np.int64)
                else:
                    pred_local = pred.astype(np.int64)
                got = choice[mi * 4 : (mi + 1) * 4].ravel()
                n = min(len(got), len(pred_local))
                n_mismatch = int(np.sum(got[:n] != pred_local[:n])) if n else -1
                print(
                    f"[gallery] f{fold} {mouse} vs published mismatches={n_mismatch}/{n} "
                    f"(got={len(got)} pub={len(pred_local)})",
                    flush=True,
                )

    np.savez_compressed(cache, logits=logits, truth=truth, choice_exp79=choice, msi=msi_a, unseen=unseen)
    return {
        "fold": fold,
        "unseen": unseen,
        "ids": ids,
        "pix": pix,
        "rendered": rendered,
        "util": util,
        "logits": logits,
        "truth": truth,
        "choice_exp79": choice,
        "msi": msi_a,
    }


def query_counts_for_bundle(root: Path, bundle: dict, window_counts_fn) -> list[np.ndarray]:
    """Loop msi exactly — session index is 0-based → session{si+1}."""
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    mice = ("mice1", "mice2")
    out = []
    for bi in range(len(bundle["msi"])):
        mi = int(bundle["msi"][bi, 0])
        si = int(bundle["msi"][bi, 1])
        mouse = mice[mi]
        e = next(
            x
            for x in entries
            if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{si + 1}"
        )
        raw, _meta = read_recording(root, e)
        # raw (2748, 4, U, T) already glyph-ordered; average trials
        raw_g = raw.mean(1) if raw.ndim == 4 else raw
        local = bundle["truth"][bi]
        gids = bundle["unseen"][local]
        out.append(window_counts_fn(raw_g[gids]))
    return out
