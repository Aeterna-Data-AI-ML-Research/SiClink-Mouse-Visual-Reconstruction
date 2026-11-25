#!/usr/bin/env python3
"""Fold-1 + 2-fold paired gate for Multi-Trial Bootstrapped exp03.

Arms: base (T=1), cand (T=1∪4∪9), fuse_all (0.5/0.5), task_routed (cand S1/S2, fuse S3).
ALLOW_KAGGLE_SUBMIT=False. Full fold n. No 87k refit / no zip.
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

OUT = ROOT / "runs" / "exp03_multitrial_aug_2fold"
OUT.mkdir(parents=True, exist_ok=True)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
TAU, BETA, TOP_M = 0.75, 0.25, 32
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
N_REP, N_K4, N_K9 = 9, 3, 2
EPOCHS, SEED, N_WORKERS = 6, 0, 1
CHAMP_EM = 21.074994391377768
CHAMP = {
    "S1": 20.14544916152954,
    "S2": 24.21658945083618,
    "S3/mice1": 19.807289123535156,
    "S3/mice2": 17.9186,
}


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
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    by_g: dict[int, list] = {}
    for it in fit:
        for m in it["members"]:
            by_g.setdefault(int(it["target"]), []).append(m)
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
    return {"stack": stack, "classes": classes, "rg": rg}


def augment_rows(stack: np.ndarray, classes: np.ndarray, rng: np.random.Generator):
    C, R, D = stack.shape
    X1 = stack.reshape(C * R, D)
    y1 = np.repeat(classes, R)
    X4, y4 = [], []
    for gi in range(C):
        for _ in range(N_K4):
            pick = rng.choice(R, size=4, replace=False)
            X4.append(stack[gi, pick].mean(0))
            y4.append(classes[gi])
    X9, y9 = [], []
    for gi in range(C):
        for _ in range(N_K9):
            pick = rng.choice(R, size=8, replace=False)
            X9.append(stack[gi, pick].mean(0))
            y9.append(classes[gi])
    X_cand = np.concatenate([X1, np.stack(X4), np.stack(X9)], 0)
    y_cand = np.concatenate([y1, np.asarray(y4, np.int64), np.asarray(y9, np.int64)], 0)
    return X1, y1, X_cand, y_cand


def run_fold(device, proto, bin_pics, S, memo, targets, fold: int) -> dict:
    log(f"=== FOLD {fold} ===")
    out = {"fold": fold, "mice": {}}
    for mouse in ("mice1", "mice2"):
        log(f"  TRAIN {mouse}…")
        pack = build_rg_and_stack(proto, mouse)
        stack, classes, rg = pack["stack"], pack["classes"], pack["rg"]
        rng = np.random.default_rng(SEED)
        X_b, y_b, X_c, y_c = augment_rows(stack, classes, rng)
        st = fit_whitened_centroids(X_b, y_b, pca_dim=256)
        Zw_b = embed_whitened(st, X_b)
        Zw_c = embed_whitened(st, X_c)
        t0 = time.perf_counter()
        model_b, cls_b, p_b = train_residual_adapter(
            Zw_b, y_b, targets, device=device, epochs=EPOCHS, seed=SEED
        )
        model_c, cls_c, p_c = train_residual_adapter(
            Zw_c, y_c, targets, device=device, epochs=EPOCHS, seed=SEED
        )
        assert np.array_equal(cls_b, cls_c)
        classes = cls_b
        log(f"    train {time.perf_counter()-t0:.1f}s")

        mouse_slots = {}
        val_map = {"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}
        for task in ("S1", "S2", "S3"):
            items = [it for it in proto[val_map[task]] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[task], (fold, mouse, task, len(items))
            Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Zq = embed_whitened(st, Xr)
            L_b = adapter_logits(model_b, Zq, p_b, device)
            L_c = adapter_logits(model_c, Zq, p_c, device)
            L_f = 0.5 * row_zscore(L_b) + 0.5 * row_zscore(L_c)
            ocf_b, mean_b = score_mbr(L_b, classes, yt, S, bin_pics, memo)
            ocf_c, mean_c = score_mbr(L_c, classes, yt, S, bin_pics, memo)
            ocf_f, mean_f = score_mbr(L_f, classes, yt, S, bin_pics, memo)
            # task_routed vector: cand on S1/S2, fuse on S3
            ocf_r = ocf_c if task in ("S1", "S2") else ocf_f
            mean_r = float(ocf_r.mean())
            key = f"{task}/{mouse}"
            mouse_slots[key] = {
                "base_ocf": mean_b,
                "cand_ocf": mean_c,
                "cand_delta": float(mean_c - mean_b),
                "fuse_ocf": mean_f,
                "fuse_delta": float(mean_f - mean_b),
                "routed_ocf": mean_r,
                "routed_delta": float(mean_r - mean_b),
                "n": int(len(yt)),
                "ocf_base": ocf_b.astype(np.float32),
                "ocf_cand": ocf_c.astype(np.float32),
                "ocf_fuse": ocf_f.astype(np.float32),
                "ocf_routed": ocf_r.astype(np.float32),
            }
            s = mouse_slots[key]
            log(
                f"    {key} base={s['base_ocf']:.3f} cand={s['cand_ocf']:.3f} "
                f"Δc={s['cand_delta']:+.3f} fuse={s['fuse_ocf']:.3f} Δf={s['fuse_delta']:+.3f} "
                f"routed={s['routed_ocf']:.3f}"
            )
        out["mice"][mouse] = mouse_slots
        memo.save()
    # Fold EM
    def em(field):
        return float(
            np.mean(
                [
                    0.5
                    * (
                        out["mice"]["mice1"][f"{t}/mice1"][field]
                        + out["mice"]["mice2"][f"{t}/mice2"][field]
                    )
                    for t in ("S1", "S2", "S3")
                ]
            )
        )

    out["em"] = {
        "base": em("base_ocf"),
        "cand": em("cand_ocf"),
        "fuse": em("fuse_ocf"),
        "routed": em("routed_ocf"),
    }
    log(
        f"  Fold-{fold} EM base={out['em']['base']:.3f} cand={out['em']['cand']:.3f} "
        f"fuse={out['em']['fuse']:.3f} routed={out['em']['routed']:.3f}"
    )
    return out


def task_means_2fold(folds, arm_field: str) -> dict:
    """Per-task 2-fold mean (avg mice, avg folds)."""
    out = {}
    for t in ("S1", "S2", "S3"):
        vals = []
        for fold_data in folds:
            vals.append(
                0.5
                * (
                    fold_data["mice"]["mice1"][f"{t}/mice1"][arm_field]
                    + fold_data["mice"]["mice2"][f"{t}/mice2"][arm_field]
                )
            )
        out[t] = float(np.mean(vals))
    out["EM"] = float(np.mean([out["S1"], out["S2"], out["S3"]]))
    return out


def paired_z_2fold(folds, arm_ocf_key: str, base_ocf_key: str = "ocf_base") -> dict:
    """Concat all 6 slots × 2 folds sample deltas; paired bootstrap z."""
    cand, base = [], []
    fold_ems = []
    for fd in folds:
        # per-fold EM delta for both_folds_pos
        em_c = fd["em"][{"ocf_fuse": "fuse", "ocf_cand": "cand", "ocf_routed": "routed"}[arm_ocf_key]]
        em_b = fd["em"]["base"]
        fold_ems.append(em_c - em_b)
        for mouse in ("mice1", "mice2"):
            for task in ("S1", "S2", "S3"):
                s = fd["mice"][mouse][f"{task}/{mouse}"]
                cand.append(s[arm_ocf_key])
                base.append(s[base_ocf_key])
    c = np.concatenate(cand)
    b = np.concatenate(base)
    boot = paired_sample_bootstrap_z(c, b, n_boot=2000, seed=0)
    return {
        **boot,
        "both_folds_pos": bool(fold_ems[0] > 0 and fold_ems[1] > 0),
        "fold_em_deltas": fold_ems,
    }


def zero_slot_regressions(folds, arm_mean_key: str, arm_delta_key: str) -> bool:
    """No slot with 2-fold mean below base (delta < 0)."""
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            d0 = folds[0]["mice"][mouse][f"{task}/{mouse}"][arm_delta_key]
            d1 = folds[1]["mice"][mouse][f"{task}/{mouse}"][arm_delta_key]
            if 0.5 * (d0 + d1) < -1e-9:
                return False
    return True


def main() -> int:
    t_all = time.perf_counter()
    (OUT / "run.log").write_text("")
    log("Multi-trial 2-fold gate start ALLOW_KAGGLE_SUBMIT=False")
    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    folds = []
    for fold in (0, 1):
        proto = build_fold_protocol(root, fold=fold, seed=0)
        folds.append(run_fold(device, proto, bin_pics, S, memo, targets, fold))

    # Fold-1 compact table
    f1 = folds[1]
    fold1_table = {}
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            key = f"{task}/{mouse}"
            s = f1["mice"][mouse][key]
            fold1_table[key] = {
                "base_ocf": s["base_ocf"],
                "cand_ocf": s["cand_ocf"],
                "cand_delta": s["cand_delta"],
                "fuse_ocf": s["fuse_ocf"],
                "fuse_delta": s["fuse_delta"],
            }
    fold1_table["Fold-1 EM"] = {
        "base_ocf": f1["em"]["base"],
        "cand_ocf": f1["em"]["cand"],
        "cand_delta": f1["em"]["cand"] - f1["em"]["base"],
        "fuse_ocf": f1["em"]["fuse"],
        "fuse_delta": f1["em"]["fuse"] - f1["em"]["base"],
    }

    arms = {
        "fuse_all": ("ocf_fuse", "fuse_ocf", "fuse_delta"),
        "task_routed": ("ocf_routed", "routed_ocf", "routed_delta"),
        "cand": ("ocf_cand", "cand_ocf", "cand_delta"),
    }
    combined = {}
    for arm, (ocf_key, mean_key, delta_key) in arms.items():
        tm = task_means_2fold(folds, mean_key)
        tm_base = task_means_2fold(folds, "base_ocf")
        pz = paired_z_2fold(folds, ocf_key)
        delta_base = tm["EM"] - tm_base["EM"]
        delta_champ = tm["EM"] - CHAMP_EM
        # champ paired z: compare arm ocf to constant champ floors per slot then concat
        # Approximate EM vs champ via bootstrap of equal-mean of task deltas from floors
        champ_vecs_c, champ_vecs_b = [], []
        for fd in folds:
            for mouse in ("mice1", "mice2"):
                for task in ("S1", "S2", "S3"):
                    s = fd["mice"][mouse][f"{task}/{mouse}"]
                    floor = CHAMP[task] if task != "S3" else CHAMP[f"S3/{mouse}"]
                    champ_vecs_c.append(s[ocf_key])
                    champ_vecs_b.append(np.full_like(s[ocf_key], floor, dtype=np.float64))
        # N-weighted vs floor is not EM; compute EM bootstrap properly
        rng = np.random.default_rng(0)
        n_boot = 2000
        boots = np.empty(n_boot)
        for i in range(n_boot):
            tds = []
            for t in ("S1", "S2", "S3"):
                # resample within each mouse-fold then average
                mvals = []
                for mouse in ("mice1", "mice2"):
                    for fd in folds:
                        o = fd["mice"][mouse][f"{t}/{mouse}"][ocf_key]
                        mvals.append(o[rng.integers(0, len(o), size=len(o))].mean())
                    floor = CHAMP[t] if t != "S3" else None
                if t != "S3":
                    tds.append(float(np.mean(mvals)) - CHAMP[t])
                else:
                    # S3: mean of mice1/mice2 means minus their floors, then average mice
                    # simpler: 0.5*(m1_2f - floor1 + m2_2f - floor2)
                    m1 = []
                    m2 = []
                    for fd in folds:
                        o1 = fd["mice"]["mice1"][f"S3/mice1"][ocf_key]
                        o2 = fd["mice"]["mice2"][f"S3/mice2"][ocf_key]
                        m1.append(o1[rng.integers(0, len(o1), size=len(o1))].mean())
                        m2.append(o2[rng.integers(0, len(o2), size=len(o2))].mean())
                    tds.append(
                        0.5
                        * (
                            (float(np.mean(m1)) - CHAMP["S3/mice1"])
                            + (float(np.mean(m2)) - CHAMP["S3/mice2"])
                        )
                    )
            boots[i] = np.mean(tds)
        se = float(boots.std(ddof=1))
        z_champ = float(delta_champ / max(se, 1e-12))
        no_reg = zero_slot_regressions(folds, mean_key, delta_key)
        combined[arm] = {
            "S1_2f": tm["S1"],
            "S2_2f": tm["S2"],
            "S3_2f": tm["S3"],
            "EM_2f": tm["EM"],
            "delta_vs_base": delta_base,
            "paired_z_vs_base": pz["z"],
            "both_folds_pos": pz["both_folds_pos"],
            "delta_vs_champ": delta_champ,
            "paired_z_vs_champ": z_champ,
            "zero_slot_regress_vs_base": no_reg,
            "base_EM_2f": tm_base["EM"],
        }

    # Promotion: prefer task_routed then fuse_all; vs champion Δ>=0.30 z>=2.5, zero regressions
    best_arm = None
    for arm in ("task_routed", "fuse_all", "cand"):
        c = combined[arm]
        if (
            c["delta_vs_champ"] >= 0.30
            and c["paired_z_vs_champ"] >= 2.5
            and c["zero_slot_regress_vs_base"]
            and c["both_folds_pos"]
        ):
            best_arm = arm
            break
    # Also allow promote on vs-base gate if champ already cleared by base? User: EM Δ >= +0.30
    # Interpret as vs champion for PROMOTE_READY (packaging gate).
    if best_arm is None:
        for arm in ("task_routed", "fuse_all"):
            c = combined[arm]
            if (
                c["delta_vs_base"] >= 0.30
                and c["paired_z_vs_base"] >= 2.5
                and c["zero_slot_regress_vs_base"]
                and c["both_folds_pos"]
                and c["delta_vs_champ"] >= 0.30
            ):
                best_arm = arm
                break

    verdict = "PROMOTE_READY" if best_arm else "HOLD"

    # Strip heavy arrays for JSON summary
    summary_folds = []
    for fd in folds:
        slim = {"fold": fd["fold"], "em": fd["em"], "slots": {}}
        for mouse in ("mice1", "mice2"):
            for task in ("S1", "S2", "S3"):
                key = f"{task}/{mouse}"
                s = fd["mice"][mouse][key]
                slim["slots"][key] = {
                    k: s[k]
                    for k in (
                        "base_ocf",
                        "cand_ocf",
                        "cand_delta",
                        "fuse_ocf",
                        "fuse_delta",
                        "routed_ocf",
                        "routed_delta",
                        "n",
                    )
                }
        summary_folds.append(slim)

    # Save OCF vectors for packaging later
    npz_payload = {}
    for fi, fd in enumerate(folds):
        for mouse in ("mice1", "mice2"):
            for task in ("S1", "S2", "S3"):
                s = fd["mice"][mouse][f"{task}/{mouse}"]
                for name in ("ocf_base", "ocf_cand", "ocf_fuse", "ocf_routed"):
                    npz_payload[f"f{fi}_{mouse}_{task}_{name}"] = s[name]
    np.savez_compressed(OUT / "ocf_vectors.npz", **npz_payload)

    out = {
        "fold1_table": fold1_table,
        "combined": combined,
        "verdict": verdict,
        "best_arm": best_arm,
        "champion_em": CHAMP_EM,
        "folds_slim": summary_folds,
        "elapsed_s": time.perf_counter() - t_all,
        "allow_kaggle_submit": False,
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=2, default=float))
    log(f"VERDICT={verdict} best_arm={best_arm}")

    print("\n=== Fold-1 ===")
    print("slot | base_ocf | cand_ocf | cand_delta | fuse_ocf | fuse_delta")
    for key in (
        "S1/mice1",
        "S1/mice2",
        "S2/mice1",
        "S2/mice2",
        "S3/mice1",
        "S3/mice2",
        "Fold-1 EM",
    ):
        s = fold1_table[key]
        label = key.replace("mice1", "m1").replace("mice2", "m2")
        print(
            f"{label:10s} | {s['base_ocf']:8.3f} | {s['cand_ocf']:8.3f} | "
            f"{s['cand_delta']:+8.3f} | {s['fuse_ocf']:8.3f} | {s['fuse_delta']:+8.3f}"
        )
    print("\n=== 2-Fold Combined ===")
    print("arm | S1_2f | S2_2f | S3_2f | EM_2f | delta_vs_base | paired_z | both_folds_pos | d_champ | z_champ")
    for arm in ("fuse_all", "task_routed", "cand"):
        c = combined[arm]
        print(
            f"{arm:12s} | {c['S1_2f']:7.3f} | {c['S2_2f']:7.3f} | {c['S3_2f']:7.3f} | "
            f"{c['EM_2f']:7.3f} | {c['delta_vs_base']:+8.3f} | {c['paired_z_vs_base']:7.2f} | "
            f"{str(c['both_folds_pos']):5s} | {c['delta_vs_champ']:+7.3f} | {c['paired_z_vs_champ']:7.2f}"
        )
    print(f"GATE={verdict} best={best_arm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
