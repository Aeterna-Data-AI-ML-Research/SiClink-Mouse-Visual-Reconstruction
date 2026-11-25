#!/usr/bin/env python3
"""Task #8: Exact-OCF Top-M MBR (H1) decode parity on Multi-Trial arm_replace.

Arms:
  mt_s1_s2_exact — MT replace on S1+S2; S3 = CHAMPION floors
  mt_s2_only_exact — MT replace on S2 only; S1+S3 = CHAMPION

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
    exact_mbr,
    explode,
    load_raw,
    pick_device,
    pool,
)
from siclink.autoresearch.h1_refit import load_h1_cfgs  # noqa: E402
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

OUT = ROOT / "runs" / "mt_exact_mbr_gate_2fold"
OUT.mkdir(parents=True, exist_ok=True)
W_3VIEW = (0.45, 0.35, 0.20)
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
N_REP, N_K4, N_K9 = 9, 3, 2
EPOCHS_CHAMP, EPOCHS_MT, SEED, N_WORKERS = 8, 6, 0, 1
CHAMP_EM = 21.074994391377768
CHAMP_S3 = {"mice1": 19.807289123535156, "mice2": 17.9186}
CHAMP_S3_TASK = 0.5 * (CHAMP_S3["mice1"] + CHAMP_S3["mice2"])  # 18.8629


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S_h1(memo, G: int) -> np.ndarray:
    """H1 bank: soft-IoU S + ExactPair memo overlay (matches h1_refit)."""
    S = np.load(CACHE / "S_soft_iou.npz")["S"].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def prepare_Zi(logits: np.ndarray, beta: float) -> np.ndarray:
    Zi0 = row_zscore(logits)
    return csls_debias(Zi0, beta=beta, hub_means=Zi0.mean(0))


def score_exact(logits, classes, yt, S, bin_pics, memo, *, tau: float, beta: float, top_m: int):
    Zi = prepare_Zi(logits, beta=beta)
    t0 = time.perf_counter()
    pred = exact_mbr(Zi, classes, S, memo, tau=tau, top_m=top_m, K=64)
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=N_WORKERS)
    return ocf, float(ocf.mean()), time.perf_counter() - t0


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
    return {"rg": rg, "cz": cz, "Xrg": Xrg, "Xcz": Xcz, "y": y, "classes": classes, "stack": stack}


def run_fold(device, proto, bin_pics, S, memo, targets, h1_cfgs, fold: int) -> dict:
    log(f"=== FOLD {fold} ===")
    out = {"fold": fold, "slots": {}}
    for mouse in ("mice1", "mice2"):
        log(f"  TRAIN {mouse}…")
        pack = build_caches_and_stack(proto, mouse)
        rg, cz = pack["rg"], pack["cz"]
        Xrg, Xcz, y = pack["Xrg"], pack["Xcz"], pack["y"]
        classes = pack["classes"]
        stack = pack["stack"]

        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        t0 = time.perf_counter()
        model_rg, classes, p_rg = train_residual_adapter(
            embed_whitened(st, Xrg), y, targets, device=device, epochs=EPOCHS_CHAMP, seed=SEED
        )
        model_cz, _, p_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS_CHAMP // 2), seed=SEED
        )
        rng = np.random.default_rng(SEED)
        X_mt, y_mt = augment_rows(stack, classes, rng)
        model_mt, cls_mt, p_mt = train_residual_adapter(
            embed_whitened(st, X_mt), y_mt, targets, device=device, epochs=EPOCHS_MT, seed=SEED
        )
        assert np.array_equal(cls_mt, classes)
        log(f"    train {time.perf_counter()-t0:.1f}s")

        for task in ("S1", "S2"):
            items = [
                it
                for it in proto[{"S1": "val_s1", "S2": "val_s2"}[task]]
                if it["mouse"] == mouse
            ]
            assert len(items) == EXPECTED[task], (fold, mouse, task, len(items))
            cfg = h1_cfgs.get(f"{mouse}/{task}", {"tau": 0.5, "beta": 0.0, "top_m": 32})
            tau, beta, top_m = float(cfg["tau"]), float(cfg["beta"]), int(cfg["top_m"])
            Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
            Xc = np.stack([pool(cz, it, huber=True) for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Zq = embed_whitened(st, Xr)
            Zqc = embed_whitened(st_cz, Xc)
            Lrg = adapter_logits(model_rg, Zq, p_rg, device)
            Lcz = adapter_logits(model_cz, Zqc, p_cz, device)
            Llda = Zq @ st["centroids_n"].T
            Lmt = adapter_logits(model_mt, Zq, p_mt, device)
            L_champ = blend([Lrg, Lcz, Llda], W_3VIEW)
            L_replace = blend([Lmt, Lcz, Llda], W_3VIEW)

            ocf_c, mean_c, dt_c = score_exact(
                L_champ, classes, yt, S, bin_pics, memo, tau=tau, beta=beta, top_m=top_m
            )
            ocf_r, mean_r, dt_r = score_exact(
                L_replace, classes, yt, S, bin_pics, memo, tau=tau, beta=beta, top_m=top_m
            )
            key = f"{task}/{mouse}"
            out["slots"][key] = {
                "champ_exact": mean_c,
                "mt_exact": mean_r,
                "delta": float(mean_r - mean_c),
                "n": int(len(yt)),
                "tau": tau,
                "beta": beta,
                "ocf_champ": ocf_c.astype(np.float32),
                "ocf_mt": ocf_r.astype(np.float32),
                "decode_s": float(dt_c + dt_r),
            }
            log(
                f"    {key} champ={mean_c:.3f} mt={mean_r:.3f} Δ={mean_r-mean_c:+.3f} "
                f"tau={tau} β={beta} decode={dt_c+dt_r:.1f}s"
            )
        memo.save()

    # S3 floors (bit-exact CHAMPION)
    for mouse in ("mice1", "mice2"):
        key = f"S3/{mouse}"
        floor = float(CHAMP_S3[mouse])
        # synthetic constant vectors for EM/paired (Δ=0); length from EXPECTED
        n = EXPECTED["S3"]
        vec = np.full(n, floor, np.float32)
        out["slots"][key] = {
            "champ_exact": floor,
            "mt_exact": floor,
            "delta": 0.0,
            "n": n,
            "tau": None,
            "beta": None,
            "ocf_champ": vec,
            "ocf_mt": vec.copy(),
            "decode_s": 0.0,
            "held_floor": True,
        }
        log(f"    {key} held floor={floor:.3f}")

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

    out["em"] = {"champ": em("champ_exact"), "mt_s1_s2": em("mt_exact")}
    # mt_s2_only: S1=champ, S2=mt, S3=floor
    s1 = 0.5 * (out["slots"]["S1/mice1"]["champ_exact"] + out["slots"]["S1/mice2"]["champ_exact"])
    s2 = 0.5 * (out["slots"]["S2/mice1"]["mt_exact"] + out["slots"]["S2/mice2"]["mt_exact"])
    out["em"]["mt_s2_only"] = float(np.mean([s1, s2, CHAMP_S3_TASK]))
    log(
        f"  Fold-{fold} EM champ={out['em']['champ']:.3f} mt_s1_s2={out['em']['mt_s1_s2']:.3f} "
        f"mt_s2_only={out['em']['mt_s2_only']:.3f}"
    )
    return out


def task_means(folds, getter) -> dict:
    out = {}
    for t in ("S1", "S2", "S3"):
        vals = []
        for fd in folds:
            vals.append(0.5 * (getter(fd, t, "mice1") + getter(fd, t, "mice2")))
        out[t] = float(np.mean(vals))
    out["EM"] = float(np.mean([out["S1"], out["S2"], out["S3"]]))
    return out


def paired_z_arm(folds, arm: str) -> dict:
    """arm in {mt_s1_s2, mt_s2_only}; compare sample OCF vs champ_exact."""
    cand, base = [], []
    fold_ems = []
    for fd in folds:
        fold_ems.append(fd["em"][arm] - fd["em"]["champ"])
        for mouse in ("mice1", "mice2"):
            for task in ("S1", "S2", "S3"):
                s = fd["slots"][f"{task}/{mouse}"]
                if arm == "mt_s2_only" and task == "S1":
                    # hold S1 at champ
                    cand.append(s["ocf_champ"])
                elif arm == "mt_s2_only" and task == "S2":
                    cand.append(s["ocf_mt"])
                elif arm == "mt_s1_s2" and task in ("S1", "S2"):
                    cand.append(s["ocf_mt"])
                else:
                    # S3 floors or held
                    cand.append(s["ocf_champ"])
                base.append(s["ocf_champ"])
    boot = paired_sample_bootstrap_z(np.concatenate(cand), np.concatenate(base), n_boot=2000, seed=0)
    return {**boot, "both_folds_pos": bool(fold_ems[0] > 0 and fold_ems[1] > 0), "fold_em_deltas": fold_ems}


def zero_slot_reg(folds, arm: str) -> bool:
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            dvals = []
            for fd in folds:
                s = fd["slots"][f"{task}/{mouse}"]
                if arm == "mt_s2_only" and task == "S1":
                    dvals.append(0.0)
                elif arm == "mt_s2_only" and task == "S2":
                    dvals.append(s["delta"])
                elif arm == "mt_s1_s2" and task in ("S1", "S2"):
                    dvals.append(s["delta"])
                else:
                    dvals.append(0.0)
            if float(np.mean(dvals)) < -1e-9:
                return False
    return True


def main() -> int:
    t_all = time.perf_counter()
    (OUT / "run.log").write_text("")
    log("MT Exact-OCF H1 gate start ALLOW_KAGGLE_SUBMIT=False")
    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S_h1(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    h1_cfgs = load_h1_cfgs()
    log(f"H1 cfgs S1/S2 example mice1/S1={h1_cfgs.get('mice1/S1')}")

    folds = []
    for fold in (0, 1):
        proto = build_fold_protocol(root, fold=fold, seed=0)
        folds.append(run_fold(device, proto, bin_pics, S, memo, targets, h1_cfgs, fold))

    def g_champ(fd, t, m):
        return fd["slots"][f"{t}/{m}"]["champ_exact"]

    def g_mt(fd, t, m):
        return fd["slots"][f"{t}/{m}"]["mt_exact"]

    def g_s2only(fd, t, m):
        if t == "S2":
            return fd["slots"][f"{t}/{m}"]["mt_exact"]
        return fd["slots"][f"{t}/{m}"]["champ_exact"]

    tm_champ = task_means(folds, g_champ)
    tm_s12 = task_means(folds, g_mt)
    tm_s2o = task_means(folds, g_s2only)
    gap = abs(tm_champ["EM"] - CHAMP_EM)
    log(f"champ_exact_repro EM={tm_champ['EM']:.4f} target={CHAMP_EM:.4f} |gap|={gap:.4f}")

    slot_table = {}
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            key = f"{task}/{mouse}"
            c0, c1 = folds[0]["slots"][key], folds[1]["slots"][key]
            champ_m = 0.5 * (c0["champ_exact"] + c1["champ_exact"])
            mt_m = 0.5 * (c0["mt_exact"] + c1["mt_exact"])
            d0 = float(c0["mt_exact"] - c0["champ_exact"])
            d1 = float(c1["mt_exact"] - c1["champ_exact"])
            if task == "S3":
                z = 0.0
            else:
                z = float(
                    paired_sample_bootstrap_z(
                        np.concatenate([c0["ocf_mt"], c1["ocf_mt"]]),
                        np.concatenate([c0["ocf_champ"], c1["ocf_champ"]]),
                        n_boot=2000,
                        seed=0,
                    )["z"]
                )
            slot_table[key] = {
                "champ_exact": champ_m,
                "mt_exact": mt_m,
                "delta": float(mt_m - champ_m),
                "paired_z": z,
                "fold0_delta": d0,
                "fold1_delta": d1,
            }

    combined = {}
    for arm, tm in (("mt_s1_s2_exact", tm_s12), ("mt_s2_only_exact", tm_s2o)):
        pz = paired_z_arm(folds, "mt_s1_s2" if arm.startswith("mt_s1") else "mt_s2_only")
        combined[arm] = {
            "S1_2f": tm["S1"],
            "S2_2f": tm["S2"],
            "S3_2f": tm["S3"],
            "EM_2f": tm["EM"],
            "delta_champ_json": tm["EM"] - CHAMP_EM,
            "paired_z": pz["z"],
            "both_folds_pos": pz["both_folds_pos"],
            "zero_slot_reg": zero_slot_reg(
                folds, "mt_s1_s2" if arm.startswith("mt_s1") else "mt_s2_only"
            ),
            "delta_vs_champ_repro": tm["EM"] - tm_champ["EM"],
        }

    best = None
    for arm in ("mt_s1_s2_exact", "mt_s2_only_exact"):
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
                npz[f"f{fi}_{mouse}_{task}_champ"] = s["ocf_champ"]
                npz[f"f{fi}_{mouse}_{task}_mt"] = s["ocf_mt"]
    np.savez_compressed(OUT / "ocf_vectors.npz", **npz)

    summary = {
        "slot_table": slot_table,
        "combined": combined,
        "champ_exact_repro": tm_champ,
        "champ_repro_gap": gap,
        "parity_ok": bool(gap < 0.03),
        "verdict": verdict,
        "best_arm": best,
        "champion_em": CHAMP_EM,
        "elapsed_s": time.perf_counter() - t_all,
        "allow_kaggle_submit": False,
        "decode": "exact_mbr_h1",
        "h1_cfgs_s1s2": {k: h1_cfgs[k] for k in h1_cfgs if k.endswith(("/S1", "/S2"))},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"VERDICT={verdict} best={best} parity_ok={gap < 0.03} elapsed={summary['elapsed_s']:.1f}s")

    print("\n=== 6-Slot (mt_s1_s2 vs champ_exact) ===")
    print("slot | champ_exact | mt_exact | delta | paired_z | fold0_delta | fold1_delta")
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            key = f"{task}/{mouse}"
            s = slot_table[key]
            label = key.replace("mice1", "m1").replace("mice2", "m2")
            print(
                f"{label:8s} | {s['champ_exact']:8.3f} | {s['mt_exact']:8.3f} | "
                f"{s['delta']:+8.3f} | {s['paired_z']:8.2f} | "
                f"{s['fold0_delta']:+8.3f} | {s['fold1_delta']:+8.3f}"
            )
    print("\n=== Promotion Gate ===")
    print("arm | S1_2f | S2_2f | S3_2f | EM_2f | Δ_champ_json | paired_z | both_folds_pos | zero_slot_reg")
    for arm in ("mt_s1_s2_exact", "mt_s2_only_exact"):
        c = combined[arm]
        print(
            f"{arm:18s} | {c['S1_2f']:7.3f} | {c['S2_2f']:7.3f} | {c['S3_2f']:7.3f} | "
            f"{c['EM_2f']:7.3f} | {c['delta_champ_json']:+8.3f} | {c['paired_z']:7.2f} | "
            f"{str(c['both_folds_pos']):5s} | {c['zero_slot_reg']}"
        )
    print(f"GATE={verdict} best={best} champ_repro={tm_champ['EM']:.4f} gap={gap:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
