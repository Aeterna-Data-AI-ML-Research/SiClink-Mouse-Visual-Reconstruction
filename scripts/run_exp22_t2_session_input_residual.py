#!/usr/bin/env python3
"""Exp22 (Codex #6): input-dependent session residual on PIN1 RG count branch.

x' = x + U(g_s ⊙ V(x)), rank-32, zero-init U. Train with 25% mean-session dropout.
Held session uses mean fit-session gain. Decoder = Exp17c (PIN1).
Pilot F0 mice1: need ≥+0.50 vs rebuilt PIN1 AND mean ≥ archived 34.949.
ALLOW_KAGGLE_SUBMIT=False. No submit.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from run_exp17_t2_sk_rank_support import (
    ALPHA,
    EPOCHS,
    N_S1,
    N_S2,
    N_S3,
    N_SK,
    PIN0_SHA,
    SEED,
    TAU_SK,
    W_3VIEW,
    build_view_pack,
    load_S,
    load_rc5,
    logits_for,
    mbr_from_support,
    prepare_Zi,
)
from siclink.autoresearch.closed_set_cv import CACHE, explode, load_raw, pool
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import (
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp22_t2_session_input_residual"
ARCHIVED_PIN1_F0M1 = 34.94916236275603
RANK, PILOT_DELTA, MEAN_DROP = 32, 0.50, 0.25
LR, BS, TRAIN_EPOCHS = 2e-3, 512, 12


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sinkhorn(L, col_power=0.5):
    log_p = L / max(TAU_SK, 1e-6)
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    P = np.exp(log_p)
    P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    for _ in range(N_SK):
        col = P.sum(axis=0, keepdims=True).clip(1e-12)
        P = P / (col ** float(col_power))
        P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def decode_pin1(Zi, classes, S):
    P = sinkhorn(Zi, 0.5)
    pred, *_ = mbr_from_support(P, classes, S, P)
    return pred


class SessionInputResidual(nn.Module):
    """x + U(g_s ⊙ V(x)); U zero-init."""

    def __init__(self, d: int, n_sess: int, rank: int = RANK):
        super().__init__()
        self.V = nn.Linear(d, rank, bias=False)
        self.U = nn.Linear(rank, d, bias=False)
        self.gain = nn.Embedding(n_sess, rank)
        nn.init.zeros_(self.U.weight)
        nn.init.zeros_(self.gain.weight)
        nn.init.normal_(self.V.weight, std=0.02)

    def forward(self, x, sess_idx, use_mean_gain: torch.Tensor | None = None):
        # use_mean_gain: bool tensor per-row or None
        h = self.V(x)
        g = self.gain(sess_idx)
        if use_mean_gain is not None:
            g_mean = self.gain.weight.mean(0, keepdim=True).expand_as(g)
            g = torch.where(use_mean_gain[:, None], g_mean, g)
        return x + self.U(g * h)


def explode_with_session(cache, fit_items):
    xs, ys, ss = [], [], []
    for it in fit_items:
        for m in it["members"]:
            xs.append(cache[m.block_key][m.sample_index])
            ys.append(int(it["target"]))
            # session from block_key mice1/sessionK
            ss.append(m.block_key.split("/")[1])
    return np.stack(xs).astype(np.float32), np.asarray(ys, np.int64), ss


def train_rg_with_sess(Zw, y, sessions, targets, device):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    classes = np.array(sorted(np.unique(y)), np.int64)
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(t)] for t in y], np.int64)
    sess_ids = sorted(set(sessions))
    s2i = {s: i for i, s in enumerate(sess_ids)}
    si = np.array([s2i[s] for s in sessions], np.int64)
    # residual on input then standard residual adapter
    from siclink.exp03_model import ResidualAdapter

    sess_mod = SessionInputResidual(Zw.shape[1], len(sess_ids)).to(device)
    adapter = ResidualAdapter(in_dim=Zw.shape[1], d_emb=targets.shape[1]).to(device)
    proto = torch.from_numpy(targets[classes]).to(device)
    opt = torch.optim.AdamW(list(sess_mod.parameters()) + list(adapter.parameters()), lr=LR, weight_decay=2e-2)
    ds = TensorDataset(torch.from_numpy(Zw), torch.from_numpy(yi), torch.from_numpy(si))
    loader = DataLoader(ds, batch_size=BS, shuffle=True, drop_last=len(ds) > BS)
    losses = []
    n_params = sum(p.numel() for p in sess_mod.parameters()) + sum(p.numel() for p in adapter.parameters())
    for ep in range(TRAIN_EPOCHS):
        sess_mod.train()
        adapter.train()
        ep_loss = 0.0
        n_b = 0
        for xb, yb, sb in loader:
            xb, yb, sb = xb.to(device), yb.to(device), sb.to(device)
            drop = torch.rand(len(xb), device=device) < MEAN_DROP
            x2 = sess_mod(xb, sb, use_mean_gain=drop)
            out = adapter(x2, prototypes=proto)
            loss = F.cross_entropy(out["logits"], yb, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += float(loss.detach().cpu())
            n_b += 1
        losses.append(ep_loss / max(n_b, 1))
        log(f"  sess+rg ep{ep+1}/{TRAIN_EPOCHS} loss={losses[-1]:.4f} params={n_params}")
    return sess_mod, adapter, classes, sess_ids, s2i, losses, n_params


@torch.no_grad()
def rg_logits_sess(sess_mod, adapter, Zw, sess_idx, targets, classes, device, mean_gain=False):
    sess_mod.eval()
    adapter.eval()
    proto = torch.from_numpy(targets[classes]).to(device)
    outs = []
    Xt = torch.from_numpy(Zw.astype(np.float32))
    St = torch.from_numpy(sess_idx.astype(np.int64))
    for i in range(0, len(Zw), 256):
        xb = Xt[i : i + 256].to(device)
        sb = St[i : i + 256].to(device)
        if mean_gain:
            drop = torch.ones(len(xb), dtype=torch.bool, device=device)
        else:
            drop = torch.zeros(len(xb), dtype=torch.bool, device=device)
        x2 = sess_mod(xb, sb, use_mean_gain=drop)
        outs.append(adapter(x2, prototypes=proto)["logits"].cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = pick_device()
    fold, mouse = 0, "mice1"
    log(f"Exp22 session input residual pilot f{fold}_{mouse} device={device}")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "exp": "exp22_t2_session_input_residual",
                "form": "x+U(g_s⊙V(x)) rank32 zeroU",
                "mean_drop_train": MEAN_DROP,
                "held_inference": "mean_fit_session_gain",
                "decoder": "PIN1 exp17c",
                "allow_kaggle_submit": False,
            },
            indent=2,
        )
    )

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(
        (ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz")
        if (ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz").exists()
        else CACHE / "exact_pair_ocf_memo.npz"
    )
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))
    targets = np.asarray(targets, np.float32)

    proto = build_fold_protocol(root, fold=fold)
    assert (
        sum(1 for it in proto["val_s1"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s2"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s3"] if it["mouse"] == mouse),
    ) == (N_S1, N_S2, N_S3)
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
    yt = np.array([int(it["target"]) for it in items], np.int64)

    base_raw = {k: load_raw(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    rc5_raw = {k: load_rc5(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    # rebuild PIN1 packs (frozen comparator for this run)
    pb = build_view_pack(base_raw, fit, targets, torch.device("cpu"))
    pr = build_view_pack(rc5_raw, fit, targets, torch.device("cpu"))
    Zi_b = prepare_Zi(logits_for(pb, items, torch.device("cpu")))
    Zi_r = prepare_Zi(logits_for(pr, items, torch.device("cpu")))
    Zi_pin1 = (1.0 - ALPHA) * Zi_b + ALPHA * Zi_r
    pred_pin1 = decode_pin1(Zi_pin1, pb["classes"], S)
    o_pin1 = eval_ocf_closed_bank(pred_pin1, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    log(f"rebuilt PIN1 mean={o_pin1.mean():.6f} archived={ARCHIVED_PIN1_F0M1:.6f} drift={abs(o_pin1.mean()-ARCHIVED_PIN1_F0M1):.6f}")

    # train session residual on RG whitened exploded trials
    Xrg, y, sess = explode_with_session(pb["rg"], fit)
    Zw_fit = embed_whitened(pb["st"], Xrg).astype(np.float32)
    sess_mod, adapter, classes, sess_ids, s2i, losses, n_params = train_rg_with_sess(
        Zw_fit, y, sess, targets, device
    )
    # val: held session → mean gain
    held = None
    # infer held session as the one not in fit members' sessions for val items
    fit_sessions = set(sess)
    val_sessions = []
    for it in items:
        # pooled item may span one session typically
        ss = [m.block_key.split("/")[1] for m in it["members"]]
        val_sessions.append(ss[0])
    # map unknown/held to mean: use index 0 placeholder + mean_gain flag
    Xr = np.stack([pool(pb["rg"], it, huber=True) for it in items]).astype(np.float32)
    Zw_val = embed_whitened(pb["st"], Xr).astype(np.float32)
    # for held sessions not in s2i, assign 0 and force mean_gain
    # Val-S2 is held-session protocol → use mean fit-session gain for all val rows
    si_val = np.zeros(len(items), np.int64)
    _ = (val_sessions, fit_sessions)  # retained for protocol audit / future logging
    L_rg_sess = rg_logits_sess(sess_mod, adapter, Zw_val, si_val, targets, classes, device, mean_gain=True)
    # freeze CZ + LDA from packs; replace only RG branch
    from siclink.autoresearch.closed_set_cv import blend as blend_logits

    Xc = np.stack([pool(pb["cz"], it, huber=True) for it in items]).astype(np.float32)
    L_cz = adapter_logits(pb["model_cz"], embed_whitened(pb["st_cz"], Xc), pb["p_cz"], torch.device("cpu"))
    L_lda = Zw_val @ pb["st"]["centroids_n"].T
    L_base_raw = blend_logits([L_rg_sess, L_cz, L_lda], W_3VIEW)
    L_rc5 = logits_for(pr, items, torch.device("cpu"))
    Zi_cand = (1.0 - ALPHA) * prepare_Zi(L_base_raw) + ALPHA * prepare_Zi(L_rc5)
    pred_c = decode_pin1(Zi_cand, pb["classes"], S)
    o_c = eval_ocf_closed_bank(pred_c, yt, bin_pics, memo, n_workers=1).astype(np.float64)

    delta_rebuild = float(o_c.mean() - o_pin1.mean())
    above_archived = float(o_c.mean()) >= ARCHIVED_PIN1_F0M1
    pilot_pass = delta_rebuild >= PILOT_DELTA and above_archived
    summary = {
        "exp": "exp22_t2_session_input_residual",
        "phase": "pilot_f0_mice1",
        "rebuilt_pin1_ocf": float(o_pin1.mean()),
        "archived_pin1_ocf": ARCHIVED_PIN1_F0M1,
        "cand_ocf": float(o_c.mean()),
        "delta_vs_rebuild": delta_rebuild,
        "above_archived": above_archived,
        "params": int(n_params),
        "loss_end": losses[-1],
        "loss_start": losses[0],
        "pilot_pass": bool(pilot_pass),
        "verdict": "CONTINUE_CONFIRM" if pilot_pass else "KILL",
        "allow_kaggle_submit": False,
        "pin0_sha": PIN0_SHA,
        "elapsed_s": time.perf_counter() - t0,
        "device": str(device),
    }
    slot = OUT / "slots" / "f0_mice1"
    slot.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(slot / "paired_scores.npz", o_pin1=o_pin1, o_cand=o_c, yt=yt)
    torch.save({"sess": sess_mod.state_dict(), "adapter": adapter.state_dict(), "sess_ids": sess_ids}, slot / "model.pt")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
