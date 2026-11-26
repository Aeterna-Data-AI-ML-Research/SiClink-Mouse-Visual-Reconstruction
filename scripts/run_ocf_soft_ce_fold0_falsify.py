#!/usr/bin/env python3
"""Fold-0 falsification: base hard-CE+LS vs sparse OCF-soft CE + expected-OCF.

ALLOW_KAGGLE_SUBMIT=False. Cloud $0. Full Fold-0 n. No Fold-1 / no zip.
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
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import (  # noqa: E402
    adapter_logits,
    train_residual_adapter,
    train_residual_adapter_ocf_soft,
)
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

OUT = ROOT / "runs" / "ocf_soft_ce_fold0_falsify"
OUT.mkdir(parents=True, exist_ok=True)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
TAU, BETA, TOP_M = 0.75, 0.25, 32
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
EPOCHS = 6
SEED = 0
T_SOFT = 5.0
K_SPARSE = 24
TAU_TRAIN = 0.5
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


def top20_id_recall(Zi: np.ndarray, classes: np.ndarray, yt: np.ndarray) -> float:
    classes = np.asarray(classes, np.int64)
    c2i = {int(c): i for i, c in enumerate(classes)}
    kk = min(20, Zi.shape[1])
    top = np.argpartition(-Zi, kk - 1, axis=1)[:, :kk]
    hit = 0
    for i, y in enumerate(yt):
        yi = c2i.get(int(y))
        if yi is not None and yi in set(top[i].tolist()):
            hit += 1
    return hit / max(len(yt), 1)


def score_arm(logits, classes, yt, S, bin_pics, memo) -> dict:
    Zi = prepare_Zi(logits)
    pred_arg = classes[np.argmax(Zi, axis=1)]
    ocf_arg = eval_ocf_closed_bank(pred_arg, yt, bin_pics, memo, n_workers=N_WORKERS)
    pred_mbr = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf_mbr = eval_ocf_closed_bank(pred_mbr, yt, bin_pics, memo, n_workers=N_WORKERS)
    return {
        "ocf": ocf_mbr,
        "ocf_mean": float(ocf_mbr.mean()),
        "ocf_argmax_mean": float(ocf_arg.mean()),
        "top20": float(top20_id_recall(Zi, classes, yt)),
        "n": int(len(yt)),
    }


def main() -> int:
    t0 = time.perf_counter()
    (OUT / "run.log").write_text("")
    log("Fold-0 soft-CE falsify start ALLOW_KAGGLE_SUBMIT=False")
    device = pick_device()
    log(f"device={device} epochs={EPOCHS}")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0, seed=0)

    q_metas = {}
    slots = {}
    train_secs = {}

    for mouse in ("mice1", "mice2"):
        log(f"TRAIN {mouse} fold0…")
        t_tr = time.perf_counter()
        rg = {}
        for key, block in proto["blocks"].items():
            if key.startswith(mouse + "/"):
                rg[key] = rank_gauss_block(load_raw(key, block))
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        Xrg, y, _ = explode(rg, fit)
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        Zw = embed_whitened(st, Xrg)

        model_b, classes, p_b = train_residual_adapter(
            Zw, y, targets, device=device, epochs=EPOCHS, seed=SEED
        )
        model_c, classes_c, p_c, q_meta = train_residual_adapter_ocf_soft(
            Zw,
            y,
            targets,
            S,
            device=device,
            epochs=EPOCHS,
            seed=SEED,
            T_soft=T_SOFT,
            K=K_SPARSE,
            tau_train=TAU_TRAIN,
        )
        assert np.array_equal(classes, classes_c)
        train_secs[mouse] = time.perf_counter() - t_tr
        q_metas[mouse] = q_meta
        log(
            f"  {mouse} train {train_secs[mouse]:.0f}s Q self_mass={q_meta['self_mass_mean']:.4f} "
            f"T_eff={q_meta['T_soft_eff']:.2f} C={q_meta['C']} tail={q_meta['tail_mass']:.1e}"
        )
        assert 0.55 <= q_meta["self_mass_mean"] <= 0.75

        val_map = {"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}
        for task in ("S1", "S2", "S3"):
            items = [it for it in proto[val_map[task]] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[task], (mouse, task, len(items))
            Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Zq = embed_whitened(st, Xr)
            sc_b = score_arm(adapter_logits(model_b, Zq, p_b, device), classes, yt, S, bin_pics, memo)
            sc_c = score_arm(adapter_logits(model_c, Zq, p_c, device), classes, yt, S, bin_pics, memo)
            boot = paired_sample_bootstrap_z(sc_c["ocf"], sc_b["ocf"], n_boot=2000, seed=0)
            key = f"{task}/{mouse.replace('mice', 'm')}"  # S1/m1 style
            key_full = f"{task}/{mouse}"
            slots[key_full] = {
                "base_ocf": sc_b["ocf_mean"],
                "cand_ocf": sc_c["ocf_mean"],
                "delta_ocf": float(sc_c["ocf_mean"] - sc_b["ocf_mean"]),
                "paired_z": boot["z"],
                "base_top20": sc_b["top20"],
                "cand_top20": sc_c["top20"],
                "base_argmax": sc_b["ocf_argmax_mean"],
                "cand_argmax": sc_c["ocf_argmax_mean"],
                "n": sc_b["n"],
            }
            s = slots[key_full]
            log(
                f"  {key_full} base={s['base_ocf']:.3f} cand={s['cand_ocf']:.3f} "
                f"Δ={s['delta_ocf']:+.3f} z={s['paired_z']:.2f} "
                f"top20 {s['base_top20']:.3f}→{s['cand_top20']:.3f}"
            )
        memo.save()

    # Fold-0 EM = equal mean of 3 task means; each task mean = mean of mice1/mice2
    task_d = {}
    for task in ("S1", "S2", "S3"):
        task_d[task] = 0.5 * (
            slots[f"{task}/mice1"]["delta_ocf"] + slots[f"{task}/mice2"]["delta_ocf"]
        )
    em_delta = float(np.mean(list(task_d.values())))
    # also absolute EM means
    em_base = float(
        np.mean(
            [
                0.5 * (slots[f"{t}/mice1"]["base_ocf"] + slots[f"{t}/mice2"]["base_ocf"])
                for t in ("S1", "S2", "S3")
            ]
        )
    )
    em_cand = float(
        np.mean(
            [
                0.5 * (slots[f"{t}/mice1"]["cand_ocf"] + slots[f"{t}/mice2"]["cand_ocf"])
                for t in ("S1", "S2", "S3")
            ]
        )
    )

    strong = [
        k
        for k, v in slots.items()
        if v["delta_ocf"] >= 0.20 and v["paired_z"] >= 2.5
    ]
    no_crash = all(v["delta_ocf"] >= -0.25 for v in slots.values())
    go = bool(em_delta >= 0.15 or (len(strong) >= 2 and no_crash))
    if not no_crash:
        go = False
    verdict = "GO_FOLD1" if go else "KILL"

    slots["Fold-0 EM"] = {
        "base_ocf": em_base,
        "cand_ocf": em_cand,
        "delta_ocf": em_delta,
        "paired_z": None,
        "base_top20": None,
        "cand_top20": None,
        "task_delta": task_d,
    }

    out = {
        "q_metas": q_metas,
        "train_secs": train_secs,
        "slots": slots,
        "strong_slots": strong,
        "no_slot_below_m0_25": no_crash,
        "verdict": verdict,
        "epochs": EPOCHS,
        "elapsed_s": time.perf_counter() - t0,
        "allow_kaggle_submit": False,
    }
    (OUT / "fold0_falsify.json").write_text(json.dumps(out, indent=2, default=float))
    log(f"VERDICT={verdict} EMΔ={em_delta:+.4f} strong={strong} elapsed={out['elapsed_s']:.0f}s")
    # compact table
    print("\nslot | base_ocf | cand_ocf | delta_ocf | paired_z | base_top20 | cand_top20")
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
        z = f"{s['paired_z']:.2f}" if s.get("paired_z") is not None else "—"
        t20b = f"{s['base_top20']:.3f}" if s.get("base_top20") is not None else "—"
        t20c = f"{s['cand_top20']:.3f}" if s.get("cand_top20") is not None else "—"
        print(
            f"{key:10s} | {s['base_ocf']:8.3f} | {s['cand_ocf']:8.3f} | "
            f"{s['delta_ocf']:+8.3f} | {z:>8s} | {t20b:>10s} | {t20c:>10s}"
        )
    print(f"GATE={verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
