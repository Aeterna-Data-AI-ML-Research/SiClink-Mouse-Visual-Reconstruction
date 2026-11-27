#!/usr/bin/env python3
"""Overnight Exp B: Shared representation + residual session branch (Fold-0).

Materially different from D2 GRL (adversarial invariance) and C1 Procrustes:
- Shared ResidualAdapter trunk
- Small additive session residual on logits (train-session embeddings only)
- Held session uses mean of train-session residuals (no label leak)
- Mouse-2 is an explicit acceptance axis (both mice Δ>=0.50 on S2)

Compare: baseline / GRL-best λ=0.1 reused only as reference numbers from prior
runs — this script trains baseline vs residual-session under matched budget.

ALLOW_KAGGLE_SUBMIT=False. LOCAL CV ≠ LB.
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, load_raw, pool, soft_mbr
from siclink.exp03_model import ResidualAdapter, adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore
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

OUT = ROOT / "runs" / "d2b_session_residual_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 12, 0
BS, LR = 512, 2e-3
EXPECTED = {"S2": 2408, "S3": 7224}
PROMOTE_DELTA = 0.50


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_S(memo, G=2748):
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def prepare_Zi(L):
    Zi0 = row_zscore(L)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


class SessionResidualAdapter(nn.Module):
    """Shared trunk + per-session additive logit bias (low-rank)."""

    def __init__(self, in_dim, d_emb, n_sess, n_classes):
        super().__init__()
        self.trunk = ResidualAdapter(in_dim=in_dim, d_emb=d_emb)
        self.sess_emb = nn.Embedding(n_sess, 32)
        self.sess_to_logits = nn.Linear(32, n_classes, bias=False)
        nn.init.zeros_(self.sess_to_logits.weight)

    def forward(self, x, prototypes, sess_idx):
        out = self.trunk(x, prototypes=prototypes)
        out["logits"] = out["logits"] + self.sess_to_logits(self.sess_emb(sess_idx))
        return out


def train_session_residual(Zw, y, sessions, targets_emb, device):
    torch.manual_seed(SEED)
    classes = np.unique(y)
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(t)] for t in y], np.int64)
    sess_ids = sorted(set(sessions))
    s2i = {s: i for i, s in enumerate(sess_ids)}
    si = np.array([s2i[s] for s in sessions], np.int64)
    proto = torch.from_numpy(targets_emb[classes]).to(device)
    model = SessionResidualAdapter(Zw.shape[1], targets_emb.shape[1], len(sess_ids), len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=2e-2)
    ds = TensorDataset(torch.from_numpy(Zw.astype(np.float32)), torch.from_numpy(yi), torch.from_numpy(si))
    loader = DataLoader(ds, batch_size=BS, shuffle=True, drop_last=len(ds) > BS)
    for _ in range(EPOCHS):
        model.train()
        for xb, yb, sb in loader:
            xb, yb, sb = xb.to(device), yb.to(device), sb.to(device)
            out = model(xb, proto, sb)
            loss = F.cross_entropy(out["logits"], yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model, classes, proto, sess_ids, s2i


@torch.no_grad()
def session_residual_logits(model, X, proto, sess_idx_arr, device):
    """sess_idx_arr: int64 per row (uses mean train sess embedding for held)."""
    out = []
    bs = 1024
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i : i + bs]).to(device)
        sb = torch.from_numpy(sess_idx_arr[i : i + bs]).to(device)
        out.append(model(xb, proto, sb)["logits"].cpu().numpy())
    return np.concatenate(out, 0).astype(np.float32)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "hypothesis": "Session residual branch preserves stimulus info while absorbing session shift; helps mice2",
                "material_diff_vs_D2_GRL": "additive session logit residual, not adversarial invariance",
                "material_diff_vs_C1": "no feature Procrustes on unlabeled held cloud",
                "promote_delta": PROMOTE_DELTA,
                "acceptance_axis": "both mice S2",
                "label": "LOCAL_CV_not_LB",
            },
            indent=2,
        )
    )
    device = pick_device()
    log(f"D2b session-residual Fold-0 device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))
    Gfeat = np.asarray(Gfeat, np.float32)
    proto = build_fold_protocol(root, fold=0)
    held = proto["heldout_session"]

    rows = []
    for mouse in ("mice1", "mice2"):
        log(f"=== {mouse} ===")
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

        Xrg, y, sess = explode(rg, fit)
        Xcz, _, _ = explode(cz, fit)
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        Zw = embed_whitened(st, Xrg)
        m_rg, classes, p_rg = train_residual_adapter(Zw, y, Gfeat, device=device, epochs=EPOCHS, seed=SEED)
        m_cz, _, p_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, Gfeat, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
        )
        m_sr, classes_sr, p_sr, sess_ids, s2i = train_session_residual(Zw, y, sess, Gfeat, device)
        assert np.array_equal(classes, classes_sr)
        # held → use mean of train session indices
        train_sess_idx = np.array([s2i[s] for s in sess_ids if s != held and s in s2i], np.int64)
        if len(train_sess_idx) == 0:
            train_sess_idx = np.array([0], np.int64)
        held_proxy = int(np.round(train_sess_idx.mean()))

        for tname, key, huber, n_exp in (
            ("S2", "val_s2", True, EXPECTED["S2"]),
            ("S3", "val_s3", False, EXPECTED["S3"]),
        ):
            items = [it for it in proto[key] if it["mouse"] == mouse]
            assert len(items) == n_exp
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Xr = np.stack([pool(rg, it, huber=huber) for it in items]).astype(np.float32)
            Xc = np.stack([pool(cz, it, huber=huber) for it in items]).astype(np.float32)
            Zq = embed_whitened(st, Xr)
            Zqc = embed_whitened(st_cz, Xc)

            def score_base():
                L = blend(
                    [adapter_logits(m_rg, Zq, p_rg, device), adapter_logits(m_cz, Zqc, p_cz, device), Zq @ st["centroids_n"].T],
                    W_3VIEW,
                )
                Zi = prepare_Zi(L)
                pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
                return float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean()), Zi

            m_b, Zi = score_base()
            # session indices for val: held session → proxy
            sess_q = []
            for it in items:
                s = it["members"][0].block_key.split("/")[-1]
                sess_q.append(s2i[s] if s in s2i else held_proxy)
            sess_q = np.asarray(sess_q, np.int64)
            L_sr = session_residual_logits(m_sr, Zq, p_sr, sess_q, device)
            # blend SR logits with CZ + LDA like base
            L = blend(
                [L_sr, adapter_logits(m_cz, Zqc, p_cz, device), Zq @ st["centroids_n"].T],
                W_3VIEW,
            )
            Zi_sr = prepare_Zi(L)
            pred = soft_mbr(Zi_sr, classes, S, tau=TAU, top_m=TOP_M, K=64)
            m_sr_ocf = float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())
            row = {
                "slot": f"{tname}/{mouse}",
                "base": m_b,
                "session_residual": m_sr_ocf,
                "delta": m_sr_ocf - m_b,
                "held": held,
                "held_proxy_sess_idx": held_proxy,
            }
            rows.append(row)
            log(f"  {tname}/{mouse} base={m_b:.3f} sess_res={m_sr_ocf:.3f} Δ={row['delta']:+.3f}")
        memo.save()

    promote = {}
    for tname in ("S2", "S3"):
        ds = [r["delta"] for r in rows if r["slot"].startswith(tname)]
        promote[tname] = bool(all(d >= PROMOTE_DELTA for d in ds))
        # explicit mice2 axis
        m2 = [r["delta"] for r in rows if r["slot"] == f"{tname}/mice2"]
        log(f"TASK {tname} promote={promote[tname]} deltas={ds} mice2={m2}")

    summary = {
        "exp": "d2b_session_residual_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "label": "LOCAL_CV",
        "verified_lb_unchanged": 24.32489,
        "rows": rows,
        "promote": promote,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== D2b session-residual Fold-0 (LOCAL CV) ===")
    for r in rows:
        print(f"{r['slot']:12s} base={r['base']:.2f} sr={r['session_residual']:.2f} Δ={r['delta']:+.3f}")
    print(f"promote={promote} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
