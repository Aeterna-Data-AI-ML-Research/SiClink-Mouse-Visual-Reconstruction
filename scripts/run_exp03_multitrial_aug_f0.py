#!/usr/bin/env python3
"""Fold-0 Multi-Trial Bootstrap inside proven exp03 ResidualAdapter.

base = T=1 only; cand = T=1 ∪ K=4∪K=9 pooled aug; fuse = 0.5 row_z blend.
ALLOW_KAGGLE_SUBMIT=False. Full Fold-0 n. No Fold-1 / no zip.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    FULL_FOLD="1",
    PYTHONUNBUFFERED="1",
    PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.0",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.autoresearch.closed_set_cv import (  # noqa: E402
    CACHE,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, train_residual_adapter  # noqa: E402
from siclink.features import load_pictures  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp03_multitrial_aug_f0"
OUT.mkdir(parents=True, exist_ok=True)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
TAU, BETA, TOP_M = 0.75, 0.25, 32
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
N_REP = 9
N_K4 = 3  # synthetic K=4 pools per glyph
N_K9 = 2  # synthetic K=9 pools per glyph
EPOCHS = 6
SEED = 0
N_WORKERS = 1


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(memo, G: int) -> np.ndarray:
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def prepare_Zi(logits: np.ndarray) -> np.ndarray:
    Zi0 = row_zscore(logits)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


def score_mbr(logits, classes, yt, S, bin_pics, memo):
    Zi = prepare_Zi(logits)
    pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=N_WORKERS)
    return ocf, float(ocf.mean())


def build_rg_and_stack(proto, mouse: str) -> dict:
    """RankGauss multiscale_v2 → (2408, 9, D) train stack + session cache."""
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    by_g: dict[int, list] = {}
    for it in fit:
        g = int(it["target"])
        for m in it["members"]:
            by_g.setdefault(g, []).append(m)
    classes = np.array(sorted(by_g.keys()), np.int64)
    assert len(classes) == 2408, (mouse, len(classes))

    rg = {}
    for key, block in proto["blocks"].items():
        if key.startswith(mouse + "/"):
            rg[key] = rank_gauss_block(load_raw(key, block))

    D = next(iter(rg.values())).shape[1]
    stack = np.zeros((len(classes), N_REP, D), np.float32)
    g2i = {int(g): i for i, g in enumerate(classes)}
    for g, mems in by_g.items():
        gi = g2i[g]
        reps = [rg[m.block_key][m.sample_index] for m in mems[:N_REP]]
        while len(reps) < N_REP:
            reps.append(reps[len(reps) % max(len(reps), 1)])
        stack[gi] = np.stack(reps[:N_REP], 0)
    return {"stack": stack, "classes": classes, "rg": rg, "D": D}


def augment_rows(stack: np.ndarray, classes: np.ndarray, rng: np.random.Generator):
    """T=1 rows + N_K4×K=4 + N_K9×K=9 pooled averages → X, y."""
    C, R, D = stack.shape
    assert R == N_REP
    # T=1
    X1 = stack.reshape(C * R, D)
    y1 = np.repeat(classes, R)
    # K=4 pools
    X4, y4 = [], []
    for gi in range(C):
        for _ in range(N_K4):
            pick = rng.choice(R, size=4, replace=False)
            X4.append(stack[gi, pick].mean(0))
            y4.append(classes[gi])
    X4 = np.stack(X4, 0).astype(np.float32)
    y4 = np.asarray(y4, np.int64)
    # K=9 pools (all reps; 2 draws with bootstrap noise via subset shuffle — use all 9 twice with tiny noise? Spec: random K=9 averages. With only 9 trials, K=9 is the full mean; draw 2 identical means is OK, or K=8.
    X9, y9 = [], []
    for gi in range(C):
        for _ in range(N_K9):
            k = 8 if R >= 8 else R
            pick = rng.choice(R, size=k, replace=False)
            X9.append(stack[gi, pick].mean(0))
            y9.append(classes[gi])
    X9 = np.stack(X9, 0).astype(np.float32)
    y9 = np.asarray(y9, np.int64)

    X_base = X1
    y_base = y1
    X_cand = np.concatenate([X1, X4, X9], 0)
    y_cand = np.concatenate([y1, y4, y9], 0)
    return X_base, y_base, X_cand, y_cand


def main() -> int:
    t_all = time.perf_counter()
    (OUT / "run.log").write_text("")
    log("exp03 multi-trial aug Fold-0 start ALLOW_KAGGLE_SUBMIT=False")
    device = pick_device()
    log(f"device={device} epochs={EPOCHS}")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0, seed=0)

    slots = {}
    train_secs = {}

    for mouse in ("mice1", "mice2"):
        log(f"=== {mouse} ===")
        pack = build_rg_and_stack(proto, mouse)
        stack, classes, rg = pack["stack"], pack["classes"], pack["rg"]
        log(f"  stack={stack.shape}")
        assert stack.shape[0] == 2408 and stack.shape[1] == 9

        rng = np.random.default_rng(SEED)
        X_base, y_base, X_cand, y_cand = augment_rows(stack, classes, rng)
        assert len(X_base) == 2408 * 9, len(X_base)
        assert len(X_cand) == 2408 * 9 + 2408 * N_K4 + 2408 * N_K9, len(X_cand)
        log(f"  rows base={len(X_base)} cand={len(X_cand)}")

        # Whitener fit on T=1 only (identical feature geometry for both arms)
        st = fit_whitened_centroids(X_base, y_base, pca_dim=256)
        Zw_b = embed_whitened(st, X_base)
        Zw_c = embed_whitened(st, X_cand)

        t_tr = time.perf_counter()
        model_b, cls_b, p_b = train_residual_adapter(
            Zw_b, y_base, targets, device=device, epochs=EPOCHS, seed=SEED
        )
        model_c, cls_c, p_c = train_residual_adapter(
            Zw_c, y_cand, targets, device=device, epochs=EPOCHS, seed=SEED
        )
        train_secs[mouse] = time.perf_counter() - t_tr
        assert np.array_equal(cls_b, cls_c)
        classes = cls_b
        nparam = sum(p.numel() for p in model_b.parameters() if p.requires_grad)
        assert nparam >= 300_000, nparam
        log(f"  train {train_secs[mouse]:.1f}s nparam={nparam}")

        val_map = {"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}
        for task in ("S1", "S2", "S3"):
            items = [it for it in proto[val_map[task]] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[task], (mouse, task, len(items))
            Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Zq = embed_whitened(st, Xr)
            L_b = adapter_logits(model_b, Zq, p_b, device)
            L_c = adapter_logits(model_c, Zq, p_c, device)
            L_f = 0.5 * row_zscore(L_b) + 0.5 * row_zscore(L_c)

            ocf_b, mean_b = score_mbr(L_b, classes, yt, S, bin_pics, memo)
            ocf_c, mean_c = score_mbr(L_c, classes, yt, S, bin_pics, memo)
            ocf_f, mean_f = score_mbr(L_f, classes, yt, S, bin_pics, memo)
            z_c = paired_sample_bootstrap_z(ocf_c, ocf_b, n_boot=2000, seed=0)["z"]
            z_f = paired_sample_bootstrap_z(ocf_f, ocf_b, n_boot=2000, seed=0)["z"]
            key = f"{task}/{mouse}"
            slots[key] = {
                "base_ocf": mean_b,
                "cand_ocf": mean_c,
                "cand_delta": float(mean_c - mean_b),
                "cand_paired_z": float(z_c),
                "fuse_ocf": mean_f,
                "fuse_delta": float(mean_f - mean_b),
                "fuse_paired_z": float(z_f),
                "n": int(len(yt)),
            }
            s = slots[key]
            log(
                f"  {key} base={s['base_ocf']:.3f} cand={s['cand_ocf']:.3f} "
                f"Δc={s['cand_delta']:+.3f} zc={s['cand_paired_z']:.2f} "
                f"fuse={s['fuse_ocf']:.3f} Δf={s['fuse_delta']:+.3f} zf={s['fuse_paired_z']:.2f}"
            )
        memo.save()

    def em_of(field_base, field_delta=None):
        means = []
        for t in ("S1", "S2", "S3"):
            means.append(
                0.5
                * (slots[f"{t}/mice1"][field_base] + slots[f"{t}/mice2"][field_base])
            )
        return float(np.mean(means))

    em_base = em_of("base_ocf")
    em_cand = em_of("cand_ocf")
    em_fuse = em_of("fuse_ocf")
    em_d_c = em_cand - em_base
    em_d_f = em_fuse - em_base

    # Stouffer z across 6 slots
    def stouffer(prefix):
        ns, zs = [], []
        for t in ("S1", "S2", "S3"):
            for m in ("mice1", "mice2"):
                s = slots[f"{t}/{m}"]
                ns.append(s["n"])
                zs.append(s[f"{prefix}_paired_z"])
        ns, zs = np.asarray(ns, float), np.asarray(zs, float)
        return float(np.sum(zs * np.sqrt(ns)) / np.sqrt(np.sum(ns)))

    z_c = stouffer("cand")
    z_f = stouffer("fuse")
    no_crash_c = all(
        slots[f"{t}/{m}"]["cand_delta"] >= -0.20
        for t in ("S1", "S2", "S3")
        for m in ("mice1", "mice2")
    )
    no_crash_f = all(
        slots[f"{t}/{m}"]["fuse_delta"] >= -0.20
        for t in ("S1", "S2", "S3")
        for m in ("mice1", "mice2")
    )
    go_c = bool(em_d_c >= 0.15 and z_c >= 2.5 and no_crash_c)
    go_f = bool(em_d_f >= 0.15 and z_f >= 2.5 and no_crash_f)
    verdict = "GO_FOLD1" if (go_c or go_f) else "KILL"

    slots["Fold-0 EM"] = {
        "base_ocf": em_base,
        "cand_ocf": em_cand,
        "cand_delta": em_d_c,
        "cand_paired_z": z_c,
        "fuse_ocf": em_fuse,
        "fuse_delta": em_d_f,
        "fuse_paired_z": z_f,
    }

    out = {
        "train_secs": train_secs,
        "slots": slots,
        "verdict": verdict,
        "go_cand": go_c,
        "go_fuse": go_f,
        "elapsed_s": time.perf_counter() - t_all,
        "allow_kaggle_submit": False,
    }
    (OUT / "fold0_multitrial.json").write_text(json.dumps(out, indent=2, default=float))
    log(f"VERDICT={verdict} cand_EMΔ={em_d_c:+.4f} zc={z_c:.2f} fuse_EMΔ={em_d_f:+.4f} zf={z_f:.2f}")

    print("\ntrain_s:", {m: round(train_secs[m], 1) for m in train_secs})
    print("slot | base_ocf | cand_ocf | cand_delta | cand_paired_z | fuse_ocf | fuse_delta | fuse_paired_z")
    for key in (
        "S1/mice1",
        "S1/mice2",
        "S2/mice1",
        "S2/mice2",
        "S3/mice1",
        "S3/mice2",
        "Fold-0 EM",
    ):
        s = slots[key]
        label = key.replace("mice1", "m1").replace("mice2", "m2")
        print(
            f"{label:10s} | {s['base_ocf']:8.3f} | {s['cand_ocf']:8.3f} | "
            f"{s['cand_delta']:+8.3f} | {s['cand_paired_z']:8.2f} | "
            f"{s['fuse_ocf']:8.3f} | {s['fuse_delta']:+8.3f} | {s['fuse_paired_z']:8.2f}"
        )
    print(f"GATE={verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
