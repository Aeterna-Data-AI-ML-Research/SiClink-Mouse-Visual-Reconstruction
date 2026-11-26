#!/usr/bin/env python3
"""GM leap gates A→D — one shot each, KEEP/KILL, no submit.

A) Build font↔glyph map via IoU match → L6 hard gate (mean OCF ≥70 on n=200)
B) FWD-V1 col-std fused with exp03 — Top-20 then paired OCF gate
C) mice2 finer-bin counts tower — Top-20 gate on S3
D) Package only if any keep clears EM Δ≥+0.30 + paired z≥3

ALLOW_KAGGLE_SUBMIT=False. Cloud $0. Full-fold n when scoring OCF.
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
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter  # noqa: E402
from siclink.features import load_pictures  # noqa: E402
from siclink.ocf_approx import zscore_logits  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore  # noqa: E402
from siclink.paired_gate import slot_gate  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    multiscale_v2_features,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "gm_leap_gates"
OUT.mkdir(parents=True, exist_ok=True)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
TAU, BETA, TOP_M = 0.75, 0.25, 32
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
CHAMP_EM = 21.074994391377768


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(memo, G):
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def decode_ocf(logits, classes, yt, S, bin_pics, memo, hub):
    Zi = row_zscore(csls_debias(logits, beta=BETA, hub_means=hub))
    pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    return eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=8), pred


def topk_recall(logits, classes, yt, k=20) -> float:
    classes = np.asarray(classes, np.int64)
    c2i = {int(c): i for i, c in enumerate(classes)}
    kk = min(k, logits.shape[1])
    top = np.argpartition(-logits, kk - 1, axis=1)[:, :kk]
    hit = 0
    for i, y in enumerate(yt):
        yi = c2i.get(int(y))
        if yi is not None and yi in set(top[i].tolist()):
            hit += 1
    return hit / max(len(yt), 1)


def crisp_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa = a >= 128
    bb = b >= 128
    inter = np.logical_and(aa, bb).sum()
    union = np.logical_or(aa, bb).sum()
    return float(inter / max(union, 1))


# -------------------- A: L6 font map + hard gate --------------------
def gate_A_l6(bin_pics: np.ndarray) -> dict:
    log("=== GATE A: build font map + L6 hard kill (n=200) ===")
    from PIL import Image, ImageDraw, ImageFont
    from siclink.metrics import eval_ocf_uint8

    font_paths = [
        ("/System/Library/Fonts/STHeiti Medium.ttc", "STHeiti", "system"),
        ("/System/Library/Fonts/Supplemental/Songti.ttc", "Songti", "system"),
        ("/Library/Fonts/Arial Unicode.ttf", "ArialUnicode", "system"),
    ]
    font = None
    meta = None
    for path, name, lic in font_paths:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, 42)
                meta = (path, name, lic)
                break
            except Exception:
                continue
    if font is None:
        out = {"verdict": "KILL", "reason": "no_font"}
        (OUT / "gate_A.json").write_text(json.dumps(out, indent=2))
        log("GATE A KILL — no font")
        return out

    # Character bank: CJK Unified Ideographs frequent block (subset for speed)
    # ~3500 chars covers most common; IoU match builds unicode map for n=200 glyphs
    chars = [chr(c) for c in range(0x4E00, 0x4E00 + 3500)]
    log(f"Rendering {len(chars)} font glyphs ({meta[1]})…")
    rend = np.zeros((len(chars), 64, 64), np.uint8)
    for i, ch in enumerate(chars):
        img = Image.new("L", (64, 64), 0)
        dr = ImageDraw.Draw(img)
        dr.text((16, 6), ch, fill=255, font=font)
        arr = np.asarray(img, np.uint8)
        m = np.zeros_like(arr)
        m[11:54, 15:53] = arr[11:54, 15:53]
        rend[i] = ((m >= 128) * 255).astype(np.uint8)

    # Flatten for fast IoU via AND/OR on packs
    def pack(imgs):
        return (imgs.reshape(len(imgs), -1) >= 128)

    Rp = pack(rend)
    rng = np.random.default_rng(0)
    gidx = rng.choice(len(bin_pics), size=min(200, len(bin_pics)), replace=False)
    Gp = pack(bin_pics[gidx])

    log("Matching n=200 glyphs → font bank via pixel IoU…")
    best_iou = np.zeros(len(gidx), np.float32)
    best_k = np.zeros(len(gidx), np.int64)
    for j in range(len(gidx)):
        g = Gp[j]
        inter = (Rp & g).sum(1)
        union = (Rp | g).sum(1)
        iou = inter / np.maximum(union, 1)
        k = int(np.argmax(iou))
        best_iou[j] = float(iou[k])
        best_k[j] = k

    # OCF of best IoU matches (true hard gate metric) — batched
    pred_u8 = rend[best_k]
    gt_u8 = bin_pics[gidx]
    ocf_scores = eval_ocf_uint8(pred_u8, gt_u8, device="cpu", batch_size=32)
    ocf_scores = [float(x) for x in np.asarray(ocf_scores).ravel()]
    unicode_map = {
        str(int(gi)): chars[int(k)] for gi, k in zip(gidx.tolist(), best_k.tolist())
    }

    mean_ocf = float(np.mean(ocf_scores))
    mean_iou = float(best_iou.mean())
    map_path = ROOT / ".cache_tmp" / "glyph_unicode_font_matched.json"
    map_path.write_text(json.dumps(unicode_map, ensure_ascii=False, indent=2), encoding="utf-8")

    keep = mean_ocf >= 70.0
    out = {
        "verdict": "KEEP" if keep else "KILL",
        "mean_seen_match_ocf": mean_ocf,
        "mean_best_iou": mean_iou,
        "n": len(ocf_scores),
        "font": {"path": meta[0], "name": meta[1], "license": meta[2]},
        "charset_size": len(chars),
        "unicode_map_path": str(map_path),
        "gate": "mean_seen_match_ocf >= 70",
    }
    (OUT / "gate_A.json").write_text(json.dumps(out, indent=2))
    log(f"GATE A {out['verdict']} mean_seen_match_ocf={mean_ocf:.2f} mean_iou={mean_iou:.3f}")
    return out


# -------------------- B: FWD-V1 fuse --------------------
def gate_B_fwd(device, bin_pics, S, memo, targets) -> dict:
    log("=== GATE B: FWD-V1 col-std ⊕ exp03 (Top-20 then paired OCF) ===")
    from siclink.autoresearch.heads_v2 import h6_v2_logits

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    # Start with S2/mice1 (strongest prior FWD signal in history)
    slots = [("S2", "mice1"), ("S2", "mice2")]
    out = {"slots": {}, "kept": []}

    for task, mouse in slots:
        fold_pack = {}
        fold0_top20_ok = False
        for fold in (0, 1):
            log(f"B fold{fold} {mouse}/{task}…")
            proto = build_fold_protocol(root, fold=fold, seed=0)
            rg = {}
            for key, block in proto["blocks"].items():
                if key.startswith(mouse + "/"):
                    rg[key] = rank_gauss_block(load_raw(key, block))
            fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
            items = [
                it
                for it in proto[{"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}[task]]
                if it["mouse"] == mouse
            ]
            assert len(items) == EXPECTED[task]
            Xrg, y, sess = explode(rg, fit)
            st = fit_whitened_centroids(Xrg, y, pca_dim=256)
            Zw = embed_whitened(st, Xrg)
            model, classes, pmap = train_residual_adapter(
                Zw, y, targets, device=device, epochs=6
            )
            Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            q_sess = [it["members"][0].block_key.split("/")[-1] for it in items]
            Zq = embed_whitened(st, Xr)
            L_exp = adapter_logits(model, Zq, pmap, device)
            hub = L_exp.mean(0)
            try:
                L_v1 = h6_v2_logits(
                    X_train=Zw,
                    y_train=y,
                    sess_train=sess,
                    X_query=Zq,
                    sess_query=q_sess,
                    bin_pics=bin_pics,
                    classes=classes,
                    device=device,
                    epochs=5,
                )
                L_v1 = (L_v1 - L_v1.mean(0, keepdims=True)) / (
                    L_v1.std(0, keepdims=True) + 1e-5
                )
            except Exception as e:
                log(f"  FWD fail {e}")
                fold_pack = None
                break
            # Fuse with [1,0] safety: pick better of pure exp03 vs 0.55/0.45 by Top-20 then OCF mean
            rec_a = topk_recall(L_exp, classes, yt, 20)
            Zb = blend([L_exp, L_v1], (0.55, 0.45))
            rec_b = topk_recall(Zb, classes, yt, 20)
            ocf_a, _ = decode_ocf(L_exp, classes, yt, S, bin_pics, memo, hub)
            ocf_b, _ = decode_ocf(Zb, classes, yt, S, bin_pics, memo, hub)
            # Cannot regress: choose fuse only if Top-20 rises AND mean OCF >= base
            use_fuse = rec_b > rec_a and float(ocf_b.mean()) >= float(ocf_a.mean())
            ocf_cand = ocf_b if use_fuse else ocf_a
            fold_pack[fold] = {
                "ocf_base": ocf_a,
                "ocf_cand": ocf_cand,
                "rec_base": rec_a,
                "rec_fuse": rec_b,
                "used_fuse": use_fuse,
            }
            log(
                f"  fold{fold} Top20 {rec_a:.4f}→{rec_b:.4f} "
                f"OCF {ocf_a.mean():.3f}→{ocf_cand.mean():.3f} fuse={use_fuse}"
            )
            if fold == 0:
                fold0_top20_ok = rec_b > rec_a
                if not fold0_top20_ok:
                    log("  Fold-0 Top-20 did not rise → KILL slot (3-min style)")
                    break

        def _fold_summary(fp):
            if not fp:
                return None
            return {
                "rec_base": float(fp["rec_base"]),
                "rec_fuse": float(fp["rec_fuse"]),
                "ocf_base_mean": float(np.mean(fp["ocf_base"])),
                "ocf_cand_mean": float(np.mean(fp["ocf_cand"])),
                "used_fuse": bool(fp["used_fuse"]),
            }

        if fold_pack is None or 0 not in fold_pack:
            out["slots"][f"{task}/{mouse}"] = {"verdict": "KILL", "reason": "fwd_fail"}
            continue
        if not fold0_top20_ok or 1 not in fold_pack:
            out["slots"][f"{task}/{mouse}"] = {
                "verdict": "KILL",
                "reason": "fold0_top20_no_rise",
                "fold0": _fold_summary(fold_pack.get(0)),
            }
            log(f"GATE B {task}/{mouse} KILL")
            continue
        gate = slot_gate(
            ocf_cand_fold0=fold_pack[0]["ocf_cand"],
            ocf_base_fold0=fold_pack[0]["ocf_base"],
            ocf_cand_fold1=fold_pack[1]["ocf_cand"],
            ocf_base_fold1=fold_pack[1]["ocf_base"],
            min_delta=0.20,
            min_z=2.5,
        )
        gate["verdict"] = "KEEP" if gate["keep"] else "KILL"
        gate["rec"] = {
            "f0": float(fold_pack[0]["rec_fuse"]),
            "f1": float(fold_pack[1]["rec_fuse"]),
            "base0": float(fold_pack[0]["rec_base"]),
            "base1": float(fold_pack[1]["rec_base"]),
        }
        out["slots"][f"{task}/{mouse}"] = gate
        if gate["keep"]:
            out["kept"].append(f"{task}/{mouse}")
        log(
            f"GATE B {task}/{mouse} {gate['verdict']} "
            f"Δ={gate['delta_mean']:+.4f} z={gate['paired_z']:.3f}"
        )

    (OUT / "gate_B.json").write_text(json.dumps(out, indent=2, default=float))
    return out


# -------------------- C: mice2 finer-bin representation --------------------
def gate_C_mice2(device, bin_pics, S, memo, targets) -> dict:
    log("=== GATE C: mice2 finer-bin (5ms) vs multiscale — Top-20 then OCF ===")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    mouse, task = "mice2", "S3"
    fold_pack = {}
    for fold in (0, 1):
        log(f"C fold{fold} {mouse}/{task}…")
        proto = build_fold_protocol(root, fold=fold, seed=0)
        # Baseline: existing multiscale cache path via load_raw (=multiscale_v2)
        rg_base, rg_fine = {}, {}
        for key, block in proto["blocks"].items():
            if not key.startswith(mouse + "/"):
                continue
            raw_ms = load_raw(key, block)  # multiscale v2 cached
            rg_base[key] = rank_gauss_block(raw_ms)
            # Finer representation: official-style 5ms count matrix (new MI vs coarse bins)
            from siclink.features import count_matrix

            fine = count_matrix(block, bin_ms=5, binary=False, average_trials=False)
            # average trials via group later through pool of members — store per-trial? 
            # count_matrix with average_trials=True gives per-sample
            fine_s = count_matrix(block, bin_ms=5, binary=False, average_trials=True)
            rg_fine[key] = rank_gauss_block(fine_s.astype(np.float32))

        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        items = [it for it in proto["val_s3"] if it["mouse"] == mouse]
        assert len(items) == EXPECTED["S3"]

        def explode_sample(cache, items_list):
            Xs, ys = [], []
            for it in items_list:
                # members already sample-level when using average_trials features keyed by sample_index
                xs = [cache[m.block_key][m.sample_index] for m in it["members"]]
                Xs.append(np.mean(np.stack(xs), 0))
                ys.append(int(it["target"]))
            return np.stack(Xs).astype(np.float32), np.asarray(ys, np.int64)

        # Train on fit using sample-level features
        def explode_fit(cache, fit_list):
            Xs, ys, sess = [], [], []
            for it in fit_list:
                for m in it["members"]:
                    Xs.append(cache[m.block_key][m.sample_index])
                    ys.append(int(it["target"]))
                    sess.append(m.block_key.split("/")[-1])
            return np.stack(Xs).astype(np.float32), np.asarray(ys, np.int64), sess

        Xb, yb, _ = explode_fit(rg_base, fit)
        Xf, yf, _ = explode_fit(rg_fine, fit)
        st_b = fit_whitened_centroids(Xb, yb, pca_dim=256)
        st_f = fit_whitened_centroids(Xf, yf, pca_dim=256)
        Zw_b = embed_whitened(st_b, Xb)
        Zw_f = embed_whitened(st_f, Xf)
        model_b, classes, p_b = train_residual_adapter(
            Zw_b, yb, targets, device=device, epochs=6
        )
        model_f, _, p_f = train_residual_adapter(
            Zw_f, yf, targets, device=device, epochs=6
        )

        Xte_b, yt = explode_sample(rg_base, items)
        Xte_f, _ = explode_sample(rg_fine, items)
        L_b = adapter_logits(model_b, embed_whitened(st_b, Xte_b), p_b, device)
        L_f = adapter_logits(model_f, embed_whitened(st_f, Xte_f), p_f, device)
        hub = L_b.mean(0)
        rec_b = topk_recall(L_b, classes, yt, 20)
        # fuse fine into base
        Z = blend([L_b, L_f], (0.55, 0.45))
        rec_f = topk_recall(Z, classes, yt, 20)
        ocf_base, _ = decode_ocf(L_b, classes, yt, S, bin_pics, memo, hub)
        ocf_cand, _ = decode_ocf(Z, classes, yt, S, bin_pics, memo, hub)
        use = rec_f > rec_b and float(ocf_cand.mean()) >= float(ocf_base.mean())
        fold_pack[fold] = {
            "ocf_base": ocf_base,
            "ocf_cand": ocf_cand if use else ocf_base,
            "rec_base": rec_b,
            "rec_fuse": rec_f,
            "used": use,
        }
        log(
            f"  fold{fold} Top20 {rec_b:.4f}→{rec_f:.4f} "
            f"OCF {ocf_base.mean():.3f}→{(ocf_cand if use else ocf_base).mean():.3f}"
        )
        if fold == 0 and not (rec_f > rec_b):
            log("  Fold-0 Top-20 no rise → KILL")
            break

    out = {"slot": f"{task}/{mouse}", "verdict": "KILL"}
    if 0 in fold_pack and fold_pack[0]["rec_fuse"] > fold_pack[0]["rec_base"] and 1 in fold_pack:
        gate = slot_gate(
            ocf_cand_fold0=fold_pack[0]["ocf_cand"],
            ocf_base_fold0=fold_pack[0]["ocf_base"],
            ocf_cand_fold1=fold_pack[1]["ocf_cand"],
            ocf_base_fold1=fold_pack[1]["ocf_base"],
            min_delta=0.20,
            min_z=2.5,
        )
        out = {**gate, "slot": f"{task}/{mouse}", "verdict": "KEEP" if gate["keep"] else "KILL"}
        out["rec"] = {
            "f0": fold_pack[0]["rec_fuse"],
            "f1": fold_pack[1]["rec_fuse"],
            "b0": fold_pack[0]["rec_base"],
            "b1": fold_pack[1]["rec_base"],
        }
    elif 0 in fold_pack:
        out["reason"] = "fold0_top20_no_rise_or_incomplete"
        out["fold0_rec"] = {
            "base": float(fold_pack[0]["rec_base"]),
            "fuse": float(fold_pack[0]["rec_fuse"]),
            "ocf_base_mean": float(np.mean(fold_pack[0]["ocf_base"])),
            "ocf_cand_mean": float(np.mean(fold_pack[0]["ocf_cand"])),
        }
    (OUT / "gate_C.json").write_text(json.dumps(out, indent=2, default=float))
    log(f"GATE C {out.get('verdict')} {out.get('slot')}")
    return out


# -------------------- D: promote / package decision --------------------
def gate_D(a, b, c) -> dict:
    log("=== GATE D: promote / package decision ===")
    kept = []
    if a.get("verdict") == "KEEP":
        kept.append(("A_L6", a))
    for slot, v in (b.get("slots") or {}).items():
        if v.get("verdict") == "KEEP":
            kept.append((f"B_{slot}", v))
    if c.get("verdict") == "KEEP":
        kept.append(("C_mice2", c))

    # Rough EM lift: each kept slot Δ_mean / 6
    em_delta = sum(float(v.get("delta_mean") or v.get("mean_seen_match_ocf") or 0) for _, v in kept if "delta_mean" in v) / 6.0
    # L6 KEEP would need full Val-S1 eval — not done; treat as incomplete for package
    if a.get("verdict") == "KEEP":
        em_delta = 0.0  # hard gate only; full L6 Val-S1 not run in this pass
        package_eligible = False
        note = "L6 hard gate passed but full Val-S1 GB2312 expand not executed in this pass"
    else:
        package_eligible = bool(
            kept
            and em_delta >= 0.30
            and all(float(v.get("paired_z", 0)) >= 3.0 for _, v in kept if "paired_z" in v)
        )
        note = "no_package" if not package_eligible else "eligible"

    out = {
        "kept": [{"id": i, **{k: v[k] for k in v if k in ("verdict", "delta_mean", "paired_z", "mean_seen_match_ocf")}} for i, v in kept],
        "em_delta_est": em_delta,
        "package_eligible": package_eligible,
        "promote": package_eligible,
        "allow_kaggle_submit": False,
        "note": note,
        "champion_em": CHAMP_EM,
        "public_lb_floor": 22.63617,
    }
    (OUT / "gate_D.json").write_text(json.dumps(out, indent=2))
    log(
        f"GATE D promote={out['promote']} package_eligible={package_eligible} "
        f"n_kept={len(kept)} em_delta_est={em_delta:+.4f} SUBMIT_LOCKED"
    )
    return out


def main() -> int:
    t0 = time.perf_counter()
    log(f"GM leap gates start ALLOW_KAGGLE_SUBMIT={ALLOW_KAGGLE_SUBMIT}")
    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    skip = set(os.environ.get("SKIP_GATES", "").upper().replace(" ", "").split(","))
    skip.discard("")

    a_path = OUT / "gate_A.json"
    b_path = OUT / "gate_B.json"
    if "A" in skip and a_path.exists():
        a = json.loads(a_path.read_text())
        log(f"SKIP A — loaded {a.get('verdict')}")
    else:
        a = gate_A_l6(bin_pics)

    if "B" in skip and b_path.exists():
        b = json.loads(b_path.read_text())
        log(f"SKIP B — loaded kept={b.get('kept')}")
    else:
        b = gate_B_fwd(device, bin_pics, S, memo, targets)

    c = gate_C_mice2(device, bin_pics, S, memo, targets)
    d = gate_D(a, b, c)

    summary = {
        "A": a,
        "B": b,
        "C": c,
        "D": d,
        "elapsed_sec": time.perf_counter() - t0,
        "allow_kaggle_submit": False,
    }
    memo.save()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"DONE elapsed={summary['elapsed_sec']:.0f}s")
    # compact scoreboard
    board = {
        "A_L6": a.get("verdict"),
        "A_mean_ocf": a.get("mean_seen_match_ocf"),
        "B_kept": b.get("kept"),
        "C": c.get("verdict"),
        "D_promote": d.get("promote"),
        "package": None,
    }
    print(json.dumps(board, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
