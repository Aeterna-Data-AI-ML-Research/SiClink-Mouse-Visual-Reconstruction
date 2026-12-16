"""FAB-27 (CPU): crisp uint8 top-k exact-OCF MBR on fused posterior (nested f4↔f5)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"
assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"

OUT = Path("fab/runs/fab27_topk_mbr")
ALPHA, TAU = 1.5, (0.12, 0.12)
TOPK = int(os.environ.get("FAB27_TOPK", "4"))
FOLDS = (4,) if os.environ.get("FAB27_FOLD_ONLY") == "1" else B.OUTER_FOLDS
GATE = dict(delta=0.30, z=2.5)


def load_memo(fold: int, pix: np.ndarray, imgs: np.ndarray) -> np.ndarray:
    path = OUT / f"memo_f{fold}.npy"
    if path.exists():
        memo = np.load(path)
        assert memo.shape == (340, 340)
        return memo
    return np.full((340, 340), np.nan, dtype=np.float64)


def fill_memo(memo, pix, imgs, pairs: np.ndarray):
    from siclink.metrics import eval_ocf_uint8

    pairs = np.unique(pairs, axis=0)
    miss = pairs[np.isnan(memo[pairs[:, 0], pairs[:, 1]])]
    if len(miss) == 0:
        return
    pred, truth = miss[:, 0], miss[:, 1]
    vals = eval_ocf_uint8(pix[pred], imgs[truth], device="cpu", batch_size=64)
    memo[pred, truth] = vals.astype(np.float64)


def scores_from_picks(memo, pix, imgs, picks: np.ndarray) -> np.ndarray:
    n = len(picks)
    qs = np.arange(n, dtype=np.int64)
    fill_memo(memo, pix, imgs, np.stack([picks, qs], 1))
    out = memo[picks, qs]
    assert np.isfinite(out).all()
    return out.astype(np.float64)


def topk_mbr(memo, pix, imgs, post: np.ndarray, k: int) -> np.ndarray:
    n = post.shape[0]
    top = np.argpartition(-post, k, axis=1)[:, :k]
    qs = np.arange(n, dtype=np.int64)
    pairs = np.stack([top.ravel(), np.repeat(qs, k)], 1)
    fill_memo(memo, pix, imgs, pairs)
    vals = memo[top, qs[:, None]]
    assert np.isfinite(vals).all()
    return vals.max(1).astype(np.float64)


def fold_vectors():
    store = {}
    for f in FOLDS:
        B.FOLD = f
        c, fd, _ = B.shipped(f)
        pix, imgs = fd["pix"], fd["imgs"]
        assert pix.dtype == np.uint8 and imgs.dtype == np.uint8
        memo = load_memo(f, pix, imgs)
        arms = {"baseline": [], "topk_mbr": []}
        for mi, m in enumerate(B.MICE):
            cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
            for s in range(4):
                sh = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                Lf = B.fuse(sh, cnn[s], ALPHA)
                pf = (c.posterior(Lf, TAU[mi]) @ fd["U"].T).argmax(1)
                post = c.posterior(Lf, TAU[mi])
                arms["baseline"].append(scores_from_picks(memo, pix, imgs, pf))
                arms["topk_mbr"].append(topk_mbr(memo, pix, imgs, post, TOPK))
                print(f"FAB-27 f{f} {m} s{s} base={arms['baseline'][-1].mean():.3f} topk={arms['topk_mbr'][-1].mean():.3f}", flush=True)
        np.save(OUT / f"memo_f{f}.npy", memo)
        store[f] = {k: np.concatenate(v) for k, v in arms.items()}
    return store


def stage_all():
    from siclink.paired_gate import paired_sample_bootstrap_z

    OUT.mkdir(parents=True, exist_ok=True)
    store = fold_vectors()
    reads = {}
    if 4 in store and 5 in store:
        for pick, read in ((4, 5), (5, 4)):
            z = paired_sample_bootstrap_z(store[read]["topk_mbr"], store[read]["baseline"], seed=927 + read)
            reads[f"f{pick}->f{read}/topk_mbr"] = dict(
                baseline=float(store[read]["baseline"].mean()),
                variant=float(store[read]["topk_mbr"].mean()),
                delta=z["delta_mean"], z=z["z"], k=TOPK)
    else:
        f = next(iter(store))
        reads[f"fold{f}_samefold"] = dict(
            baseline=float(store[f]["baseline"].mean()),
            topk_mbr=float(store[f]["topk_mbr"].mean()),
            delta=float(store[f]["topk_mbr"].mean() - store[f]["baseline"].mean()),
            k=TOPK,
            note="FAB27_FOLD_ONLY; nested read needs folds 4 and 5")
    stat_gate = all(
        reads.get(f"f{pick}->f{read}/topk_mbr", {}).get("delta", -1) >= GATE["delta"]
        and reads.get(f"f{pick}->f{read}/topk_mbr", {}).get("z", -1) >= GATE["z"]
        for pick, read in ((4, 5), (5, 4))
        if f"f{pick}->f{read}/topk_mbr" in reads)
    report = dict(
        reads=reads,
        gate=GATE,
        topk=TOPK,
        folds=list(FOLDS),
        pass_any=False,
        stat_gate_only=stat_gate,
        uint8_bank_only=True,
        oracle_decode_leak=(
            "argmax OCF(render_c, GT_query) among posterior top-k uses fold truth at decode; not deployable on public blocks"
        ),
        deployable_pass=False,
        submitted=False,
    )
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    stage_all()