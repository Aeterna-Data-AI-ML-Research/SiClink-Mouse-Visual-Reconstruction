#!/usr/bin/env python3
"""Task #7: splice Multi-Trial ResidualAdapter into CHAMPION 3-view + hybrid Exact-OCF MBR.

Arms on S1/S2 (S3 held bit-exact at champ 3-view):
  champ_repro: blend([Lrg_T1, Lcz, Llda], w=0.45/0.35/0.20)
  arm_replace: blend([Lrg_MT, Lcz, Llda], same w)
  arm_blend:   0.5*row_z(champ_3view) + 0.5*row_z(Lrg_MT)

ALLOW_KAGGLE_SUBMIT=False. Full fold n. No 87k / no zip.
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
    blend,
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import (  # noqa: E402
    adapter_logits,
    soft_clip_np,
    train_residual_adapter,
)
from siclink.features import load_pictures  # noqa: E402
from siclink.ocf_bank import (  # noqa: E402
    ExactPairOCFMemo,
    csls_debias,
    eval_ocf_closed_bank,
    row_zscore,
)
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

OUT = ROOT / "runs" / "champ_multitrial_splice_2fold"
OUT.mkdir(parents=True, exist_ok=True)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
TAU, BETA, TOP_M = 0.75, 0.25, 32
W_3VIEW = (0.45, 0.35, 0.20)
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
N_REP, N_K4, N_K9 = 9, 3, 2
EPOCHS_CHAMP, EPOCHS_MT, SEED, N_WORKERS = 8, 6, 0, 1
CHAMP_EM = 21.074994391377768
CHAMP_SLOTS = {
    "S1/mice1": 20.14544916152954,
    "S1/mice2": 20.14544916152954,
    "S2/mice1": 24.21658945083618,
    "S2/mice2": 24.21658945083618,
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
    return X_cand, y_cand


def build_caches_and_stack(proto, mouse: str):
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    rg, cz = {}, {}
    for key, block in proto["blocks"].items():
        if not key.startswith(mouse + "/"):
            continue
        raw = load_raw(key, block)
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)

    Xrg, y, _ = explode(rg, fit)
    Xcz, _, _ = explode(cz, fit)
    classes = np.array(sorted(np.unique(y)), np.int64)
    assert len(classes) == 2408, (mouse, len(classes))

    by_g: dict[int, list] = {}
    for it in fit:
        for m in it["members"]:
            by_g.setdefault(int(it["target"]), []).append(m)
    D = next(iter(rg.values())).shape[1]
    stack = np.zeros((len(classes), N_REP, D), np.float32)
    g2i = {int(g): i for i, g in enumerate(classes)}
    for g, mems in by_g.items():
        gi = g2i[g]
        reps = [rg[m.block_key][m.sample_index] for m in mems[:N_REP]]
        while len(reps) < N_REP:
            reps.append(reps[len(reps) % max(len(reps), 1)])
        stack[gi] = np.stack(reps[:N_REP], 0)
    return {
        "rg": rg,
        "cz": cz,
        "Xrg": Xrg,
        "Xcz": Xcz,
        "y": y,
        "classes": classes,
        "stack": stack,
    }


def run_fold(device, proto, bin_pics, S, memo, targets, fold: int) -> dict:
    log(f"=== FOLD {fold} ===")
    out = {"fold": fold, "slots": {}}
    for mouse in ("mice1", "mice2"):
        log(f"  TRAIN {mouse}…")
        pack = build_caches_and_stack(proto, mouse)
        rg, cz = pack["rg"], pack["cz"]
        Xrg, Xcz, y = pack["Xrg"], pack["Xcz"], pack["y"]
        classes_fit = pack["classes"]
        stack = pack["stack"]

        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        Zw = embed_whitened(st, Xrg)
        Zw_cz = embed_whitened(st_cz, Xcz)

        t0 = time.perf_counter()
        model_rg, classes, p_rg = train_residual_adapter(
            Zw, y, targets, device=device, epochs=EPOCHS_CHAMP, seed=SEED
        )
        model_cz, _, p_cz = train_residual_adapter(
            Zw_cz, y, targets, device=device, epochs=max(6, EPOCHS_CHAMP // 2), seed=SEED
        )
        assert np.array_equal(classes, classes_fit)

        rng = np.random.default_rng(SEED)
        X_mt, y_mt = augment_rows(stack, classes, rng)
        # MT whitener fit on T=1 explode (same st) — embed MT rows with champ st
        Zw_mt = embed_whitened(st, X_mt)
        model_mt, cls_mt, p_mt = train_residual_adapter(
            Zw_mt, y_mt, targets, device=device, epochs=EPOCHS_MT, seed=SEED
        )
        assert np.array_equal(cls_mt, classes)
        log(f"    train {time.perf_counter()-t0:.1f}s n_champ={len(y)} n_mt={len(y_mt)}")

        for task in ("S1", "S2", "S3"):
            items = [
                it
                for it in proto[{"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}[task]]
                if it["mouse"] == mouse
            ]
            assert len(items) == EXPECTED[task], (fold, mouse, task, len(items))
            use_huber = task in ("S1", "S2")
            Xr = np.stack([pool(rg, it, huber=use_huber) for it in items]).astype(np.float32)
            Xc = np.stack([pool(cz, it, huber=use_huber) for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)

            Zq = embed_whitened(st, Xr)
            Zqc = embed_whitened(st_cz, Xc)
            Lrg = adapter_logits(model_rg, Zq, p_rg, device)
            Lcz = adapter_logits(model_cz, Zqc, p_cz, device)
            Llda = Zq @ st["centroids_n"].T
            Lmt = adapter_logits(model_mt, Zq, p_mt, device)

            L_champ = blend([Lrg, Lcz, Llda], W_3VIEW)
            L_replace = blend([Lmt, Lcz, Llda], W_3VIEW)
            L_blend = 0.5 * row_zscore(L_champ) + 0.5 * row_zscore(Lmt)

            # Physical T routing: S3 (T=1) stays on champ 3-view for all arms
            if task == "S3":
                L_replace = L_champ
                L_blend = L_champ

            ocf_c, mean_c = score_mbr(L_champ, classes, yt, S, bin_pics, memo)
            ocf_r, mean_r = score_mbr(L_replace, classes, yt, S, bin_pics, memo)
            ocf_b, mean_b = score_mbr(L_blend, classes, yt, S, bin_pics, memo)

            key = f"{task}/{mouse}"
            slot = {
                "champ_ocf": mean_c,
                "replace_ocf": mean_r,
                "replace_delta": float(mean_r - mean_c),
                "blend_ocf": mean_b,
                "blend_delta": float(mean_b - mean_c),
                "n": int(len(yt)),
                "ocf_champ": ocf_c.astype(np.float32),
                "ocf_replace": ocf_r.astype(np.float32),
                "ocf_blend": ocf_b.astype(np.float32),
                "champ_json_floor": float(CHAMP_SLOTS[key]),
            }
            out["slots"][key] = slot
            log(
                f"    {key} champ={mean_c:.3f} replace={mean_r:.3f} Δr={slot['replace_delta']:+.3f} "
                f"blend={mean_b:.3f} Δb={slot['blend_delta']:+.3f} floor={CHAMP_SLOTS[key]:.3f}"
            )
        memo.save()

    # Fold EM from mice-averaged task means
    def em(field: str) -> float:
        return float(
            np.mean(
                [
                    0.5
                    * (
                        out["slots"][f"{t}/mice1"][field]
                        + out["slots"][f"{t}/mice2"][field]
                    )
                    for t in ("S1", "S2", "S3")
                ]
            )
        )

    out["em"] = {
        "champ": em("champ_ocf"),
        "replace": em("replace_ocf"),
        "blend": em("blend_ocf"),
    }
    log(
        f"  Fold-{fold} EM champ={out['em']['champ']:.3f} replace={out['em']['replace']:.3f} "
        f"blend={out['em']['blend']:.3f}"
    )
    return out


def task_means_2fold(folds, field: str) -> dict:
    out = {}
    for t in ("S1", "S2", "S3"):
        vals = []
        for fd in folds:
            vals.append(
                0.5
                * (
                    fd["slots"][f"{t}/mice1"][field]
                    + fd["slots"][f"{t}/mice2"][field]
                )
            )
        out[t] = float(np.mean(vals))
    out["EM"] = float(np.mean([out["S1"], out["S2"], out["S3"]]))
    return out


def paired_vs_champ(folds, arm_key: str) -> dict:
    cand, base = [], []
    fold_ems = []
    for fd in folds:
        fold_ems.append(fd["em"][{"ocf_replace": "replace", "ocf_blend": "blend"}[arm_key]] - fd["em"]["champ"])
        for mouse in ("mice1", "mice2"):
            for task in ("S1", "S2", "S3"):
                s = fd["slots"][f"{task}/{mouse}"]
                cand.append(s[arm_key])
                base.append(s["ocf_champ"])
    boot = paired_sample_bootstrap_z(np.concatenate(cand), np.concatenate(base), n_boot=2000, seed=0)
    return {
        **boot,
        "both_folds_pos": bool(fold_ems[0] > 0 and fold_ems[1] > 0),
        "fold_em_deltas": fold_ems,
    }


def zero_slot_reg(folds, delta_field: str) -> bool:
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            d0 = folds[0]["slots"][f"{task}/{mouse}"][delta_field]
            d1 = folds[1]["slots"][f"{task}/{mouse}"][delta_field]
            if 0.5 * (d0 + d1) < -1e-9:
                return False
    return True


def slot_paired_z(folds, arm_key: str, mouse: str, task: str) -> float:
    c = np.concatenate([fd["slots"][f"{task}/{mouse}"][arm_key] for fd in folds])
    b = np.concatenate([fd["slots"][f"{task}/{mouse}"]["ocf_champ"] for fd in folds])
    return float(paired_sample_bootstrap_z(c, b, n_boot=2000, seed=0)["z"])


def main() -> int:
    t_all = time.perf_counter()
    (OUT / "run.log").write_text("")
    log("Champ multitrial splice 2-fold start ALLOW_KAGGLE_SUBMIT=False")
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

    tm_champ = task_means_2fold(folds, "champ_ocf")
    repro_gap = abs(tm_champ["EM"] - CHAMP_EM)
    log(f"CHAMP repro EM={tm_champ['EM']:.4f} target={CHAMP_EM:.4f} |gap|={repro_gap:.4f}")

    slot_table = {}
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            key = f"{task}/{mouse}"
            c0 = folds[0]["slots"][key]
            c1 = folds[1]["slots"][key]
            champ_m = 0.5 * (c0["champ_ocf"] + c1["champ_ocf"])
            rep_m = 0.5 * (c0["replace_ocf"] + c1["replace_ocf"])
            bl_m = 0.5 * (c0["blend_ocf"] + c1["blend_ocf"])
            slot_table[key] = {
                "champ_ocf": champ_m,
                "replace_ocf": rep_m,
                "replace_delta": float(rep_m - champ_m),
                "replace_z": slot_paired_z(folds, "ocf_replace", mouse, task),
                "blend_ocf": bl_m,
                "blend_delta": float(bl_m - champ_m),
                "blend_z": slot_paired_z(folds, "ocf_blend", mouse, task),
            }

    combined = {}
    for arm, ocf_key, mean_key, dkey in (
        ("arm_replace", "ocf_replace", "replace_ocf", "replace_delta"),
        ("arm_blend", "ocf_blend", "blend_ocf", "blend_delta"),
    ):
        tm = task_means_2fold(folds, mean_key)
        pz = paired_vs_champ(folds, ocf_key)
        delta_repro = tm["EM"] - tm_champ["EM"]
        delta_json = tm["EM"] - CHAMP_EM
        combined[arm] = {
            "S1_2f": tm["S1"],
            "S2_2f": tm["S2"],
            "S3_2f": tm["S3"],
            "EM_2f": tm["EM"],
            "delta_vs_champ_repro": delta_repro,
            "paired_z": pz["z"],
            "both_folds_pos": pz["both_folds_pos"],
            "zero_slot_reg": zero_slot_reg(folds, dkey),
            "delta_vs_champ_json": delta_json,
        }

    best = None
    for arm in ("arm_replace", "arm_blend"):
        c = combined[arm]
        if (
            c["EM_2f"] >= CHAMP_EM + 0.30
            and c["paired_z"] >= 2.5
            and c["both_folds_pos"]
            and c["zero_slot_reg"]
        ):
            best = arm
            break
    verdict = "PROMOTE_READY" if best else "HOLD"

    npz = {}
    for fi, fd in enumerate(folds):
        for mouse in ("mice1", "mice2"):
            for task in ("S1", "S2", "S3"):
                s = fd["slots"][f"{task}/{mouse}"]
                for name in ("ocf_champ", "ocf_replace", "ocf_blend"):
                    npz[f"f{fi}_{mouse}_{task}_{name}"] = s[name]
    np.savez_compressed(OUT / "ocf_vectors.npz", **npz)

    slim_folds = []
    for fd in folds:
        slim = {"fold": fd["fold"], "em": fd["em"], "slots": {}}
        for k, s in fd["slots"].items():
            slim["slots"][k] = {
                kk: s[kk]
                for kk in (
                    "champ_ocf",
                    "replace_ocf",
                    "replace_delta",
                    "blend_ocf",
                    "blend_delta",
                    "n",
                    "champ_json_floor",
                )
            }
        slim_folds.append(slim)

    summary = {
        "slot_table": slot_table,
        "combined": combined,
        "champ_repro": tm_champ,
        "champ_repro_gap": repro_gap,
        "verdict": verdict,
        "best_arm": best,
        "champion_em": CHAMP_EM,
        "folds_slim": slim_folds,
        "elapsed_s": time.perf_counter() - t_all,
        "allow_kaggle_submit": False,
        "decode": "hybrid_soft_mbr",
        "w_3view": list(W_3VIEW),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"VERDICT={verdict} best_arm={best} elapsed={summary['elapsed_s']:.1f}s")

    print("\n=== 6-Slot 2-Fold ===")
    print("slot | champ_ocf | replace_ocf | replace_Δ | replace_z | blend_ocf | blend_Δ | blend_z")
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            key = f"{task}/{mouse}"
            s = slot_table[key]
            label = key.replace("mice1", "m1").replace("mice2", "m2")
            print(
                f"{label:8s} | {s['champ_ocf']:8.3f} | {s['replace_ocf']:8.3f} | "
                f"{s['replace_delta']:+8.3f} | {s['replace_z']:8.2f} | "
                f"{s['blend_ocf']:8.3f} | {s['blend_delta']:+8.3f} | {s['blend_z']:8.2f}"
            )
    print("\n=== Promotion Gate ===")
    print("arm | S1_2f | S2_2f | S3_2f | EM_2f | Δ_champ | paired_z | both_folds_pos | zero_slot_reg")
    for arm in ("arm_replace", "arm_blend"):
        c = combined[arm]
        print(
            f"{arm:12s} | {c['S1_2f']:7.3f} | {c['S2_2f']:7.3f} | {c['S3_2f']:7.3f} | "
            f"{c['EM_2f']:7.3f} | {c['delta_vs_champ_json']:+8.3f} | {c['paired_z']:7.2f} | "
            f"{str(c['both_folds_pos']):5s} | {c['zero_slot_reg']}"
        )
    print(f"GATE={verdict} best={best} champ_repro_EM={tm_champ['EM']:.4f} gap={repro_gap:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
