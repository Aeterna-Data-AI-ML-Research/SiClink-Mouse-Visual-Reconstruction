#!/usr/bin/env python3
"""Unattended DS climber — several hours toward tomorrow submit readiness.

Queue (Mac MPS only, ALLOW_KAGGLE_SUBMIT=False):
  E1  S3/mice2 session-quantile align + soft-CE (vs floor 17.9186)
  E2  Soft-CE longer train (epochs=12) on all 6 slots vs champ-abs floors
  E3  S2/mice2 session-align (if E1/E2 leave headroom)
  E4  If any KEEP clears EM path ≥+0.30 → write package plan (no submit)

Logs: runs/unattended_ds_climber/
Target aspiration: close gap toward 35–40 LB; honest gates still apply.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    FULL_FOLD="1",
    PYTHONUNBUFFERED="1",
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
from siclink.exp08.session_rg import rank_gauss_apply, rank_gauss_fit  # noqa: E402
from siclink.features import load_pictures  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore  # noqa: E402
from siclink.paired_gate import slot_gate  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
    multiscale_v2_features,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "unattended_ds_climber"
OUT.mkdir(parents=True, exist_ok=True)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
TAU, BETA, TOP_M = 0.75, 0.25, 32
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
CHAMP_EM = 21.074994391377768
FLOOR_S3_MICE2 = 17.9186
CHAMP_S2 = 24.21658945083618
CHAMP_S1 = 20.14544916152954
CHAMP_S3_M1 = 19.807289123535156
SEED = 0


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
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


def prepare_logits(logits: np.ndarray):
    Zi0 = row_zscore(logits)
    hub = Zi0.mean(0)
    return csls_debias(Zi0, beta=BETA, hub_means=hub)


def score_mbr(logits, classes, yt, S, bin_pics, memo):
    Zi = prepare_logits(logits)
    pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=8)
    return ocf, float(ocf.mean())


def session_of(item) -> str:
    return item["members"][0].block_key.split("/")[-1]


def build_rg_session_aligned(proto, mouse: str) -> dict:
    """Inductive: fit RankGauss per train session; apply frozen quantiles to val.

    Cross-day / unseen sessions fall back to block-own RankGauss.
    """
    train_sess = set()
    for it in proto["train_fit"]:
        if it["mouse"] != mouse:
            continue
        for m in it["members"]:
            train_sess.add(m.block_key.split("/")[-1])

    fits = {}
    raw_cache = {}
    for key, block in proto["blocks"].items():
        if not key.startswith(mouse + "/"):
            continue
        raw = load_raw(key, block)
        raw_cache[key] = raw
        sess = key.split("/")[-1]
        if sess in train_sess:
            fits[sess] = rank_gauss_fit(raw)

    rg = {}
    for key, raw in raw_cache.items():
        sess = key.split("/")[-1]
        if sess in fits:
            rg[key] = rank_gauss_apply(raw, fits[sess])
        else:
            rg[key] = rank_gauss_block(raw)
    return rg, {"train_sessions": sorted(train_sess), "n_fits": len(fits)}


def build_rg_block_own(proto, mouse: str) -> dict:
    rg = {}
    for key, block in proto["blocks"].items():
        if key.startswith(mouse + "/"):
            rg[key] = rank_gauss_block(load_raw(key, block))
    return rg


def eval_mouse_task(
    *,
    device,
    proto,
    rg,
    targets,
    S,
    bin_pics,
    memo,
    mouse: str,
    task: str,
    soft: bool,
    epochs: int,
):
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    val_key = {"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}[task]
    items = [it for it in proto[val_key] if it["mouse"] == mouse]
    assert len(items) == EXPECTED[task], (mouse, task, len(items))

    Xrg, y, _ = explode(rg, fit)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    Zw = embed_whitened(st, Xrg)
    Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
    yt = np.array([int(it["target"]) for it in items], np.int64)
    Zq = embed_whitened(st, Xr)

    if soft:
        model, classes, proto_t, qmeta = train_residual_adapter_ocf_soft(
            Zw, y, targets, S, device=device, epochs=epochs, seed=SEED
        )
    else:
        model, classes, proto_t = train_residual_adapter(
            Zw, y, targets, device=device, epochs=epochs, seed=SEED
        )
        qmeta = None
    L = adapter_logits(model, Zq, proto_t, device)
    ocf, mean = score_mbr(L, classes, yt, S, bin_pics, memo)
    return {
        "ocf": ocf,
        "mean": mean,
        "n": int(len(yt)),
        "qmeta": qmeta,
        "soft": soft,
    }


# -------------------- E1: S3/mice2 session align --------------------
def experiment_E1(device, bin_pics, S, memo, targets) -> dict:
    log("=== E1 S3/mice2 session-quantile align + soft-CE vs floor ===")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    mouse, task = "mice2", "S3"
    fold_pack = {}
    for fold in (0, 1):
        log(f"E1 fold{fold}…")
        proto = build_fold_protocol(root, fold=fold, seed=0)
        rg_base = build_rg_block_own(proto, mouse)
        rg_align, meta = build_rg_session_aligned(proto, mouse)
        log(f"  align meta={meta}")
        base = eval_mouse_task(
            device=device,
            proto=proto,
            rg=rg_base,
            targets=targets,
            S=S,
            bin_pics=bin_pics,
            memo=memo,
            mouse=mouse,
            task=task,
            soft=False,
            epochs=8,
        )
        # cand: session-align features + soft-CE
        cand = eval_mouse_task(
            device=device,
            proto=proto,
            rg=rg_align,
            targets=targets,
            S=S,
            bin_pics=bin_pics,
            memo=memo,
            mouse=mouse,
            task=task,
            soft=True,
            epochs=8,
        )
        d = cand["mean"] - base["mean"]
        d_floor = cand["mean"] - FLOOR_S3_MICE2
        log(
            f"  fold{fold} base={base['mean']:.3f} cand={cand['mean']:.3f} "
            f"Δtwin={d:+.3f} Δfloor={d_floor:+.3f}"
        )
        fold_pack[fold] = {"base": base, "cand": cand, "delta_twin": d, "delta_floor": d_floor}
        if fold == 0 and cand["mean"] < FLOOR_S3_MICE2 + 0.20:
            log("E1 Fold-0 failed floor+0.20 early kill")
            out = {
                "verdict": "KILL",
                "reason": "fold0_below_floor_plus_0.20",
                "fold0": {
                    "base": base["mean"],
                    "cand": cand["mean"],
                    "delta_floor": d_floor,
                },
            }
            (OUT / "E1.json").write_text(json.dumps(out, indent=2, default=float))
            return out

    gate = slot_gate(
        ocf_cand_fold0=fold_pack[0]["cand"]["ocf"],
        ocf_base_fold0=fold_pack[0]["base"]["ocf"],
        ocf_cand_fold1=fold_pack[1]["cand"]["ocf"],
        ocf_base_fold1=fold_pack[1]["base"]["ocf"],
        min_delta=0.20,
        min_z=2.5,
    )
    # Also require absolute beat of champion floor
    mean_cand = 0.5 * (fold_pack[0]["cand"]["mean"] + fold_pack[1]["cand"]["mean"])
    abs_ok = mean_cand >= FLOOR_S3_MICE2 + 0.80  # path toward +0.30 EM needs ~+1.8; 0.8 continues
    gate["verdict"] = "KEEP" if (gate["keep"] and abs_ok) else "KILL"
    gate["mean_cand_2fold"] = mean_cand
    gate["delta_vs_floor"] = mean_cand - FLOOR_S3_MICE2
    gate["abs_ok"] = abs_ok
    if not abs_ok and gate["keep"]:
        gate["reason"] = "twin_keep_but_abs_lt_floor_plus_0.80"
        gate["verdict"] = "KILL"
    log(
        f"E1 {gate['verdict']} Δ={gate.get('delta_mean', 0):+.4f} z={gate.get('paired_z', 0):.3f} "
        f"abs={mean_cand:.3f} vs floor {FLOOR_S3_MICE2}"
    )
    (OUT / "E1.json").write_text(json.dumps(gate, indent=2, default=float))
    return gate


# -------------------- E2: soft-CE epochs=12 all slots vs champ floors --------------------
def experiment_E2(device, bin_pics, S, memo, targets) -> dict:
    log("=== E2 soft-CE epochs=12 · 6 slots · gate vs champ abs ===")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    floors = {
        "S1": CHAMP_S1,
        "S2": CHAMP_S2,
        "S3": {"mice1": CHAMP_S3_M1, "mice2": FLOOR_S3_MICE2},
    }
    # Fold-0 all mice
    fold0 = {}
    for mouse in ("mice1", "mice2"):
        log(f"E2 TRAIN {mouse} fold0…")
        proto = build_fold_protocol(root, fold=0, seed=0)
        rg = build_rg_block_own(proto, mouse)
        fold0[mouse] = {}
        for task in ("S1", "S2", "S3"):
            base = eval_mouse_task(
                device=device, proto=proto, rg=rg, targets=targets, S=S,
                bin_pics=bin_pics, memo=memo, mouse=mouse, task=task,
                soft=False, epochs=12,
            )
            cand = eval_mouse_task(
                device=device, proto=proto, rg=rg, targets=targets, S=S,
                bin_pics=bin_pics, memo=memo, mouse=mouse, task=task,
                soft=True, epochs=12,
            )
            floor = floors[task] if task != "S3" else floors["S3"][mouse]
            fold0[mouse][task] = {
                "base": base, "cand": cand,
                "delta_twin": cand["mean"] - base["mean"],
                "delta_champ": cand["mean"] - float(floor),
                "floor": float(floor),
            }
            log(
                f"  {mouse}/{task} f0 twinΔ={fold0[mouse][task]['delta_twin']:+.3f} "
                f"champΔ={fold0[mouse][task]['delta_champ']:+.3f} "
                f"cand={cand['mean']:.3f}"
            )

    pass_mice = set()
    early = {}
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            key = f"{task}/{mouse}"
            d = fold0[mouse][task]["delta_champ"]
            # Must beat champion absolute by +0.10 on Fold-0 to continue
            if d >= 0.10:
                early[key] = "PASS"
                pass_mice.add(mouse)
                log(f"E2 FOLD0 {key} PASS champΔ={d:+.3f}")
            else:
                early[key] = "KILL"
                log(f"E2 FOLD0 {key} KILL champΔ={d:+.3f}")

    fold1 = {}
    for mouse in sorted(pass_mice):
        log(f"E2 TRAIN {mouse} fold1…")
        proto = build_fold_protocol(root, fold=1, seed=0)
        rg = build_rg_block_own(proto, mouse)
        fold1[mouse] = {}
        for task in ("S1", "S2", "S3"):
            if early[f"{task}/{mouse}"] != "PASS":
                continue
            base = eval_mouse_task(
                device=device, proto=proto, rg=rg, targets=targets, S=S,
                bin_pics=bin_pics, memo=memo, mouse=mouse, task=task,
                soft=False, epochs=12,
            )
            cand = eval_mouse_task(
                device=device, proto=proto, rg=rg, targets=targets, S=S,
                bin_pics=bin_pics, memo=memo, mouse=mouse, task=task,
                soft=True, epochs=12,
            )
            floor = floors[task] if task != "S3" else floors["S3"][mouse]
            fold1[mouse][task] = {
                "base": base, "cand": cand,
                "delta_champ": cand["mean"] - float(floor),
                "floor": float(floor),
            }
            log(
                f"  {mouse}/{task} f1 champΔ={fold1[mouse][task]['delta_champ']:+.3f} "
                f"cand={cand['mean']:.3f}"
            )

    slots, kept = {}, []
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            key = f"{task}/{mouse}"
            if early[key] == "KILL":
                slots[key] = {
                    "verdict": "KILL",
                    "reason": "fold0_champ_delta_lt_0.10",
                    "fold0": fold0[mouse][task]["delta_champ"],
                    "cand0": fold0[mouse][task]["cand"]["mean"],
                }
                continue
            if mouse not in fold1 or task not in fold1[mouse]:
                slots[key] = {"verdict": "KILL", "reason": "fold1_missing"}
                continue
            # Gate vs twin for z, but also require both folds beat champ
            gate = slot_gate(
                ocf_cand_fold0=fold0[mouse][task]["cand"]["ocf"],
                ocf_base_fold0=fold0[mouse][task]["base"]["ocf"],
                ocf_cand_fold1=fold1[mouse][task]["cand"]["ocf"],
                ocf_base_fold1=fold1[mouse][task]["base"]["ocf"],
                min_delta=0.20,
                min_z=2.5,
            )
            c0 = fold0[mouse][task]["cand"]["mean"]
            c1 = fold1[mouse][task]["cand"]["mean"]
            floor = fold0[mouse][task]["floor"]
            abs_ok = (c0 >= floor + 0.05) and (c1 >= floor + 0.05)
            mean2 = 0.5 * (c0 + c1)
            gate["champ_delta_2fold"] = mean2 - floor
            gate["verdict"] = "KEEP" if (gate["keep"] and abs_ok) else "KILL"
            if gate["keep"] and not abs_ok:
                gate["reason"] = "twin_ok_abs_fail"
            slots[key] = gate
            if gate["verdict"] == "KEEP":
                kept.append(key)
            log(
                f"E2 GATE {key} {gate['verdict']} twinΔ={gate.get('delta_mean', 0):+.3f} "
                f"champΔ={gate['champ_delta_2fold']:+.3f} z={gate.get('paired_z', 0):.2f}"
            )

    out = {"slots": slots, "kept": kept, "early": early, "epochs": 12}
    (OUT / "E2.json").write_text(json.dumps(out, indent=2, default=float))
    return out


# -------------------- E3: S2/mice2 session align --------------------
def experiment_E3(device, bin_pics, S, memo, targets) -> dict:
    log("=== E3 S2/mice2 session-align + soft-CE ===")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    mouse, task = "mice2", "S2"
    fold_pack = {}
    for fold in (0, 1):
        proto = build_fold_protocol(root, fold=fold, seed=0)
        rg_b = build_rg_block_own(proto, mouse)
        rg_a, meta = build_rg_session_aligned(proto, mouse)
        log(f"E3 fold{fold} align={meta}")
        base = eval_mouse_task(
            device=device, proto=proto, rg=rg_b, targets=targets, S=S,
            bin_pics=bin_pics, memo=memo, mouse=mouse, task=task,
            soft=False, epochs=10,
        )
        cand = eval_mouse_task(
            device=device, proto=proto, rg=rg_a, targets=targets, S=S,
            bin_pics=bin_pics, memo=memo, mouse=mouse, task=task,
            soft=True, epochs=10,
        )
        d = cand["mean"] - base["mean"]
        d_champ = cand["mean"] - CHAMP_S2
        log(
            f"  fold{fold} base={base['mean']:.3f} cand={cand['mean']:.3f} "
            f"Δtwin={d:+.3f} Δchamp={d_champ:+.3f}"
        )
        fold_pack[fold] = {"base": base, "cand": cand, "delta_champ": d_champ}
        if fold == 0 and (d < 0.10 or d_champ < -0.5):
            out = {
                "verdict": "KILL",
                "reason": "fold0_weak",
                "delta_twin": d,
                "delta_champ": d_champ,
                "cand": cand["mean"],
            }
            (OUT / "E3.json").write_text(json.dumps(out, indent=2, default=float))
            log(f"E3 KILL {out['reason']}")
            return out

    gate = slot_gate(
        ocf_cand_fold0=fold_pack[0]["cand"]["ocf"],
        ocf_base_fold0=fold_pack[0]["base"]["ocf"],
        ocf_cand_fold1=fold_pack[1]["cand"]["ocf"],
        ocf_base_fold1=fold_pack[1]["base"]["ocf"],
        min_delta=0.20,
        min_z=2.5,
    )
    mean_c = 0.5 * (fold_pack[0]["cand"]["mean"] + fold_pack[1]["cand"]["mean"])
    gate["champ_delta"] = mean_c - CHAMP_S2
    gate["verdict"] = "KEEP" if (gate["keep"] and mean_c > CHAMP_S2) else "KILL"
    log(f"E3 {gate['verdict']} Δ={gate.get('delta_mean', 0):+.3f} champΔ={gate['champ_delta']:+.3f}")
    (OUT / "E3.json").write_text(json.dumps(gate, indent=2, default=float))
    return gate


def promote_and_prepare(results: dict) -> dict:
    log("=== D promote / tomorrow-submit readiness ===")
    kept = []
    for eid, r in results.items():
        if isinstance(r, dict) and r.get("verdict") == "KEEP":
            kept.append(eid)
        if isinstance(r, dict) and r.get("kept"):
            kept.extend([f"{eid}:{k}" for k in r["kept"]])

    # Conservative EM estimate from known deltas only
    em_delta = 0.0
    if results.get("E1", {}).get("verdict") == "KEEP":
        em_delta += float(results["E1"].get("delta_vs_floor", 0)) / 6.0
    for k in results.get("E2", {}).get("kept") or []:
        g = results["E2"]["slots"][k]
        em_delta += float(g.get("champ_delta_2fold", g.get("delta_mean", 0))) / 6.0
    if results.get("E3", {}).get("verdict") == "KEEP":
        em_delta += float(results["E3"].get("champ_delta", 0)) / 6.0

    package_eligible = bool(kept and em_delta >= 0.30)
    out = {
        "kept": kept,
        "em_delta_est": em_delta,
        "package_eligible": package_eligible,
        "promote": package_eligible,
        "allow_kaggle_submit": False,
        "tomorrow_submit_ready": package_eligible,
        "aspiration_lb_40": False,  # honest: need structural leaps beyond current stack
        "public_lb_floor": 22.63617,
        "champion_em": CHAMP_EM,
        "est_lb_if_promote": 22.63617 + max(em_delta, 0) * 1.1,  # rough CV→LB factor
        "note": (
            "Submit remains locked. Package only if promote. "
            "40+ LB requires forward-encoder / open-set leaps not cleared tonight."
        ),
    }
    (OUT / "promote.json").write_text(json.dumps(out, indent=2))
    # Tomorrow checklist artifact
    checklist = {
        "ALLOW_KAGGLE_SUBMIT": False,
        "must_unlock_before_submit": True,
        "package_cmd_when_ready": (
            "sources/kaggle_submission_adapter/convert_to_kaggle.py "
            "→ upload kaggle_submission.zip only"
        ),
        "local_ocf_required": True,
        "kept_levers": kept,
        "package_eligible": package_eligible,
    }
    (OUT / "tomorrow_submit_checklist.json").write_text(json.dumps(checklist, indent=2))
    log(
        f"D promote={out['promote']} EMΔ={em_delta:+.4f} kept={kept} "
        f"tomorrow_ready={package_eligible} SUBMIT_LOCKED"
    )
    return out


def main() -> int:
    t0 = time.perf_counter()
    (OUT / "run.log").write_text("")
    log(f"UNATTENDED DS CLIMBER start ALLOW_KAGGLE_SUBMIT={ALLOW_KAGGLE_SUBMIT}")
    status = {"phase": "init", "results": {}, "errors": []}
    (OUT / "status.json").write_text(json.dumps(status, indent=2))

    device = pick_device()
    log(f"device={device}")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    results = {}
    for name, fn in (
        ("E1", experiment_E1),
        ("E2", experiment_E2),
        ("E3", experiment_E3),
    ):
        status["phase"] = name
        (OUT / "status.json").write_text(json.dumps({**status, "results": {k: (v.get('verdict') if isinstance(v, dict) else v) for k, v in results.items()}}, indent=2, default=str))
        try:
            results[name] = fn(device, bin_pics, S, memo, targets)
        except Exception as e:
            log(f"{name} ERROR {e}")
            traceback.print_exc()
            results[name] = {"verdict": "ERROR", "error": str(e)}
            status["errors"].append({"exp": name, "error": str(e)})

    promo = promote_and_prepare(results)
    memo.save()
    summary = {
        "results": results,
        "promote": promo,
        "elapsed_sec": time.perf_counter() - t0,
        "allow_kaggle_submit": False,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    status["phase"] = "done"
    (OUT / "status.json").write_text(json.dumps({"phase": "done", "promote": promo, "elapsed_sec": summary["elapsed_sec"]}, indent=2, default=float))
    log(f"DONE elapsed={summary['elapsed_sec']:.0f}s")
    print(json.dumps({"kept": promo["kept"], "promote": promo["promote"], "em_delta_est": promo["em_delta_est"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
