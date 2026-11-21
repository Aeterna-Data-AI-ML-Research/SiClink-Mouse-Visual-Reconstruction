#!/usr/bin/env python3
"""Train exp01 inductive encoder (per-mouse) with Fold-0 validation.

Demo:     caffeinate -dimsu python scripts/train_exp01.py
Official: caffeinate -dimsu python scripts/train_exp01.py --official --cache-tmp

ALLOW_KAGGLE_SUBMIT stays False — no upload.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import compact_v1_features  # noqa: E402
from siclink.metrics import equal_mean, eval_ocf_uint8  # noqa: E402
from siclink.models.exp01_encoder import (  # noqa: E402
    Exp01Config,
    Exp01Encoder,
    dice_loss_with_logits,
    info_nce,
)
from siclink.paths import (  # noqa: E402
    ALLOW_KAGGLE_SUBMIT,
    copy_small_artifact_to_repo,
    load_paths,
    resolve_official_root,
)
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

SESSION_TO_ID = {f"session{i}": i - 1 for i in range(1, 6)}


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class FoldFitDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return {
            "x": torch.from_numpy(r["x"]),
            "y": torch.from_numpy(r["y"]),
            "glyph": torch.tensor(r["glyph"], dtype=torch.long),
            "session": torch.tensor(r["session"], dtype=torch.long),
            "log_t": torch.tensor([r["log_t"]], dtype=torch.float32),
        }


def _pool_feat(cache, item) -> np.ndarray:
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def build_feature_cache(proto) -> dict[str, np.ndarray]:
    cache = {}
    for key, block in proto["blocks"].items():
        cache[key] = compact_v1_features(block, standardize_block=True)
    return cache


def materialize_rows(proto, items, cache, bin_pics, *, dynamic_T: bool, rng: np.random.Generator):
    rows = []
    for it in items:
        members = list(it["members"])
        T_avail = len(members)
        if dynamic_T and T_avail > 1:
            # sample synthetic T in {1,4,min(20,T_avail)}
            choices = [1]
            if T_avail >= 4:
                choices.append(4)
            if T_avail >= 9:
                choices.append(min(20, T_avail))
            T = int(rng.choice(choices))
            pick = rng.choice(T_avail, size=min(T, T_avail), replace=False)
            members = [members[i] for i in pick]
        x = np.mean(np.stack([cache[m.block_key][m.sample_index] for m in members], 0), 0).astype(np.float32)
        glyph = int(it["target"])
        y = (bin_pics[glyph].astype(np.float32) / 255.0)[None]  # (1,64,64)
        sess = it.get("session") or members[0].session
        rows.append(
            {
                "x": x,
                "y": y,
                "glyph": glyph,
                "session": SESSION_TO_ID.get(sess, 0),
                "log_t": float(math.log(max(len(members), 1))),
                "mouse": it["mouse"],
            }
        )
    return rows


@torch.no_grad()
def evaluate_mouse(model, device, cache, bin_pics, items_by_task, *, max_ocf=256, seed=0):
    model.eval()
    proto_z = model.glyph_prototypes()
    rng = np.random.default_rng(seed)
    out = {}
    scores = {}
    for tname, items in items_by_task.items():
        if not items:
            continue
        # accuracy / retrieval on all; OCF on capped
        xs, sess, logt, glyphs = [], [], [], []
        for it in items:
            xs.append(_pool_feat(cache, it))
            members = it["members"]
            sess_name = it.get("session") or members[0].session
            sess.append(SESSION_TO_ID.get(sess_name, 0))
            logt.append(math.log(max(len(members), 1)))
            glyphs.append(int(it["target"]))
        X = torch.from_numpy(np.stack(xs)).to(device)
        sid = torch.tensor(sess, dtype=torch.long, device=device)
        lt = torch.tensor(logt, dtype=torch.float32, device=device).unsqueeze(1)
        pred = model(X, session_id=sid, log_t=lt)
        logits = pred["logits"]
        z = pred["z"]
        # pixel decode hard threshold
        pix = (torch.sigmoid(logits) > 0.45).float().cpu().numpy()[:, 0]
        pix_u8 = (pix * 255).astype(np.uint8)
        # retrieval top1
        sim = z @ proto_z.t()
        top1 = sim.argmax(1).cpu().numpy()
        bank_u8 = bin_pics[top1]

        gts = bin_pics[np.asarray(glyphs)]
        # choose decode: S1 prefer pixels or retrieval; S2/S3 prefer retrieval
        if tname == "S1":
            # score both on subset
            n = min(max_ocf, len(items))
            idx = rng.choice(len(items), size=n, replace=False) if len(items) > n else np.arange(len(items))
            ocf_pix = float(eval_ocf_uint8(pix_u8[idx], gts[idx]).mean())
            ocf_ret = float(eval_ocf_uint8(bank_u8[idx], gts[idx]).mean())
            use = bank_u8 if ocf_ret >= ocf_pix else pix_u8
            primary = "retrieval" if ocf_ret >= ocf_pix else "pixels"
            ocf = ocf_ret if primary == "retrieval" else ocf_pix
            out[tname] = {"ocf": ocf, "ocf_pixels": ocf_pix, "ocf_retrieval": ocf_ret, "primary": primary, "n": int(n)}
            scores[tname] = ocf
        else:
            # Top-1 accuracy among all
            acc = float((top1 == np.asarray(glyphs)).mean())
            n = min(max_ocf, len(items))
            idx = rng.choice(len(items), size=n, replace=False) if len(items) > n else np.arange(len(items))
            ocf = float(eval_ocf_uint8(bank_u8[idx], gts[idx]).mean())
            ocf_pix = float(eval_ocf_uint8(pix_u8[idx], gts[idx]).mean())
            out[tname] = {
                "top1_acc": acc,
                "ocf_retrieval": ocf,
                "ocf_pixels": ocf_pix,
                "n_acc": len(items),
                "n_ocf": int(n),
            }
            scores[tname] = ocf  # primary = retrieval for closed-set
    if all(t in scores for t in ("S1", "S2", "S3")):
        out["equal_mean"] = equal_mean(scores["S1"], scores["S2"], scores["S3"])
        out["S1"], out["S2"], out["S3"] = scores["S1"], scores["S2"], scores["S3"]
    return out


def train_one_mouse(
    *,
    mouse: str,
    proto,
    cache,
    bin_pics,
    device,
    epochs: int,
    batch_size: int,
    lr: float,
    out_dir: Path,
    demo: bool,
):
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    if len(fit) < 2:
        return None
    mouse_feats = [v for k, v in cache.items() if k.startswith(f"{mouse}/")]
    if not mouse_feats:
        return None
    in_dim = int(mouse_feats[0].shape[1])
    n_glyphs = len(bin_pics)
    cfg = Exp01Config(in_dim=in_dim, n_glyphs=n_glyphs, d_model=256 if not demo else 128, d_proj=128 if not demo else 64)
    model = Exp01Encoder(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    rng = np.random.default_rng(0)
    rows = materialize_rows(proto, fit, cache, bin_pics, dynamic_T=True, rng=rng)
    # filter to this mouse only (already)
    ds = FoldFitDataset(rows)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=len(ds) > batch_size)

    val_items = {
        "S1": [it for it in proto["val_s1"] if it["mouse"] == mouse],
        "S2": [it for it in proto["val_s2"] if it["mouse"] == mouse],
        "S3": [it for it in proto["val_s3"] if it["mouse"] == mouse],
    }

    history = []
    best = {"equal_mean": -1.0}
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            glyph = batch["glyph"].to(device)
            sess = batch["session"].to(device)
            log_t = batch["log_t"].to(device)
            out = model(x, session_id=sess, log_t=log_t)
            bce = nn.functional.binary_cross_entropy_with_logits(out["logits"], y)
            dice = dice_loss_with_logits(out["logits"], y)
            nce = info_nce(out["z"], glyph, model.glyph_prototypes())
            loss = 0.5 * bce + 0.5 * dice + 0.5 * nce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))

        # light val every epoch on demo; every 2 on official
        do_val = demo or (epoch % 2 == 0) or epoch == epochs
        rec = {"epoch": epoch, "loss": float(np.mean(losses)) if losses else None}
        if do_val:
            metrics = evaluate_mouse(
                model,
                device,
                cache,
                bin_pics,
                val_items,
                max_ocf=128 if demo else 256,
                seed=epoch,
            )
            rec["val"] = metrics
            em = metrics.get("equal_mean", -1)
            print(
                f"[{mouse}] epoch {epoch}/{epochs} loss={rec['loss']:.4f} "
                f"valEM={em if em is not None else float('nan'):.2f} "
                f"S={metrics.get('S1'), metrics.get('S2'), metrics.get('S3')}",
                flush=True,
            )
            if em is not None and em > best["equal_mean"]:
                best = {"equal_mean": em, **metrics, "epoch": epoch}
                ckpt = {
                    "model": model.state_dict(),
                    "cfg": cfg.__dict__,
                    "mouse": mouse,
                    "epoch": epoch,
                    "metrics": metrics,
                }
                torch.save(ckpt, out_dir / f"{mouse}_best.pt")
        else:
            print(f"[{mouse}] epoch {epoch}/{epochs} loss={rec['loss']:.4f}", flush=True)
        history.append(rec)

    elapsed = time.perf_counter() - t0
    return {"mouse": mouse, "best": best, "history": history, "elapsed_sec": elapsed, "in_dim": in_dim, "cfg": cfg.__dict__}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--cache-tmp", action="store_true", default=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    paths = load_paths(ROOT)
    if args.official:
        root = resolve_official_root(cache_tmp=args.cache_tmp, repo=ROOT)
        epochs = args.epochs or 12
        batch_size = args.batch_size or 256
        demo = False
    else:
        root = paths.demo
        epochs = args.epochs or 5
        batch_size = args.batch_size or 8
        demo = True

    device = pick_device()
    print(f"device={device} root={root} epochs={epochs} official={args.official}", flush=True)

    # Prefer /tmp; fall back to volume cache if system disk is full
    out_tmp = Path("/tmp/siclink_exp01")
    try:
        out_tmp.mkdir(parents=True, exist_ok=True)
        (out_tmp / ".probe").write_text("ok")
        (out_tmp / ".probe").unlink()
    except OSError:
        out_tmp = paths.root / ".cache_tmp" / "siclink_exp01"
        out_tmp.mkdir(parents=True, exist_ok=True)
    out_repo = paths.root / "runs" / "exp01" / ("official" if args.official else "demo") / f"fold{args.fold}"
    out_repo.mkdir(parents=True, exist_ok=True)

    proto = build_fold_protocol(root, fold=args.fold, seed=0)
    bin_pics = binarize_glyphs(proto["pictures"])
    print(
        f"Fold{args.fold} held={proto['heldout_session']} fit={len(proto['train_fit'])} "
        f"S1={len(proto['val_s1'])} S2={len(proto['val_s2'])} S3={len(proto['val_s3'])}",
        flush=True,
    )
    cache = build_feature_cache(proto)
    for k, v in cache.items():
        print(f" cached {k} {v.shape}", flush=True)

    results = {
        "allow_kaggle_submit": False,
        "official": args.official,
        "fold": args.fold,
        "heldout_session": proto["heldout_session"],
        "device": str(device),
        "epochs": epochs,
        "mice": {},
    }
    ems = []
    for mouse in ("mice1", "mice2"):
        mouse_out = out_tmp / mouse
        mouse_out.mkdir(exist_ok=True)
        rec = train_one_mouse(
            mouse=mouse,
            proto=proto,
            cache=cache,
            bin_pics=bin_pics,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            lr=args.lr,
            out_dir=mouse_out,
            demo=demo,
        )
        if rec is None:
            continue
        results["mice"][mouse] = {
            "best": rec["best"],
            "elapsed_sec": rec["elapsed_sec"],
            "in_dim": rec["in_dim"],
            "cfg": rec["cfg"],
            "history": rec["history"],
        }
        if "equal_mean" in rec["best"]:
            ems.append(rec["best"]["equal_mean"])
        # copy small ckpt? large — keep in /tmp only; copy metrics
        ckpt = mouse_out / f"{mouse}_best.pt"
        if ckpt.exists():
            # store under runs but warn size — only if demo small; official keep path note
            dest = out_repo / f"{mouse}_best.pt"
            if demo or ckpt.stat().st_size < 50_000_000:
                copy_small_artifact_to_repo(ckpt, dest)
            else:
                results["mice"][mouse]["ckpt_tmp"] = str(ckpt)

    # macro equal mean across mice
    if len(ems) == 2:
        # average per-task across mice from best
        s1 = np.mean([results["mice"][m]["best"].get("S1", float("nan")) for m in results["mice"]])
        s2 = np.mean([results["mice"][m]["best"].get("S2", float("nan")) for m in results["mice"]])
        s3 = np.mean([results["mice"][m]["best"].get("S3", float("nan")) for m in results["mice"]])
        results["macro"] = {
            "S1": float(s1),
            "S2": float(s2),
            "S3": float(s3),
            "equal_mean": equal_mean(float(s1), float(s2), float(s3)),
            "mice_equal": {m: results["mice"][m]["best"].get("equal_mean") for m in results["mice"]},
        }
    results["vs_exp00_v2"] = {"exp00_v2_equal_mean": 16.47, "note": "compare macro.equal_mean"}

    metrics_path = out_tmp / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    copy_small_artifact_to_repo(metrics_path, out_repo / "metrics.json")
    copy_small_artifact_to_repo(metrics_path, paths.root / "runs" / "exp01" / "metrics.json")

    notes = out_repo / "NOTES.md"
    notes.write_text(
        f"""# exp01 run notes

- ALLOW_KAGGLE_SUBMIT: False
- official: {args.official}
- fold: {args.fold} heldout: {proto['heldout_session']}
- device: {device}
- epochs: {epochs}, batch_size: {batch_size}, lr: {args.lr}
- features: compact_v1 (10ms@20-220 + 50ms coarse + pop), block-own z-score
- loss: 0.5 BCE + 0.5 Dice + 0.5 InfoNCE
- decode: S1 best(pixels, retrieval); S2/S3 retrieval Top-1 glyph
- macro: {json.dumps(results.get('macro'), indent=2)}
""",
        encoding="utf-8",
    )
    print(json.dumps(results.get("macro"), indent=2))
    print("wrote", out_repo / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
