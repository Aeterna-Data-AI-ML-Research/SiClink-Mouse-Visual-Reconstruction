#!/usr/bin/env python3
"""EXP92B — ST-UnitAttn encoder + List-Transformer Top-200 reranker (Fold-0 T3/T2). Mac MPS."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp92b_decoder"
CACHE = REPO / ".cache_tmp" / "exp92b_decoder"
RUNS = REPO / "runs"
EXP70 = RUNS / "exp70_union_reranker"
EXP76 = RUNS / "exp76_supervised_match"
C92A = REPO / ".cache_tmp" / "exp92a_oof_t2t3"
C91 = REPO / ".cache_tmp" / "exp91_t2_4fold"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
assert not str(CACHE).startswith("/tmp")

TAG_TRANS = "TRANSDUCTIVE"
ALPHA_GRID = [0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50]
BANDS = [(2, 5), (5, 10), (10, 16), (16, 25)]  # 20-50,50-100,100-160,160-250 ms


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|exp92b] {msg}", flush=True)


def save(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float))
    log(f"wrote {OUT / name}")


def device_prefer() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def crisp_pix(images):
    return (np.asarray(images) >= 128).astype(np.uint8) * 255


def paired_z(a, b, seed=92):
    from siclink.paired_gate import paired_sample_bootstrap_z

    return paired_sample_bootstrap_z(np.asarray(a, np.float64), np.asarray(b, np.float64), seed=seed)


def metrics_L(L):
    n = L.shape[0]
    order = np.argsort(-L, 1)
    truth = np.arange(n)
    return {
        "top1": float((order[:, 0] == truth).mean()),
        "r_at_100": float((order[:, :100] == truth[:, None]).any(1).mean()),
        "r_at_200": float((order[:, :200] == truth[:, None]).any(1).mean()),
    }


def neural_features_4(raw, unit_w=None):
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)
    if unit_w is not None:
        counts = counts * unit_w[None, None, :, None]
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def split_half_reliability(raw):
    a, b = raw[:, :2].mean(1), raw[:, 2:].mean(1)
    U = a.shape[1]
    r = np.zeros(U)
    for u in range(U):
        xa, xb = a[:, u].reshape(len(a), -1).ravel(), b[:, u].reshape(len(b), -1).ravel()
        if xa.std() < 1e-8 or xb.std() < 1e-8:
            continue
        r[u] = float(np.corrcoef(xa, xb)[0, 1])
    return np.nan_to_num(r, nan=0.0)


def preprocess_trial(raw_trial: np.ndarray, mean_tot: float | None = None) -> np.ndarray:
    """raw_trial (N,U,25) → Anscombe + gain-norm. Returns (N,U,25)."""
    c = np.maximum(raw_trial.astype(np.float64), 0.0)
    tot = c.sum(-1, keepdims=True)
    mt = float(tot.mean()) if mean_tot is None else float(mean_tot)
    c = c / (tot + 1e-6) * mt
    return (2.0 * np.sqrt(c + 0.375)).astype(np.float32)


def standardize(x, mu=None, sd=None):
    if mu is None:
        mu = x.mean((0, 1), keepdims=True)
        sd = np.maximum(x.std((0, 1), keepdims=True), 0.12)
    return ((x - mu) / sd).astype(np.float32), mu, sd


# ═══════════════════════════════════════════════════════════════
# Models
# ═══════════════════════════════════════════════════════════════
class STUnitAttnEncoder(nn.Module):
    def __init__(self, n_units: int, d_model: int = 32, d_out: int = 192, n_heads: int = 4, n_layers: int = 2, drop: float = 0.15):
        super().__init__()
        self.n_units = n_units
        self.d_model = d_model
        self.d_out = d_out
        # multi-scale temporal stem (shared across units)
        self.conv3 = nn.Conv1d(1, d_model // 2, 3, padding=1)
        self.conv5 = nn.Conv1d(1, d_model // 2, 5, padding=2)
        self.conv9 = nn.Conv1d(1, d_model // 2, 9, padding=4)
        self.temp_attn = nn.Linear(d_model // 2 * 3, 1)
        self.unit_emb = nn.Embedding(n_units, d_model)
        self.proj_in = nn.Linear(d_model // 2 * 3, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=drop, batch_first=True, norm_first=True, activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.pool_attn = nn.Linear(d_model, 1)
        self.readout = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_out))
        # exp69-style 4-band residual
        self.band_mlp = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(n_units * 4, 640),
            nn.LayerNorm(640),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(640, d_out),
        )
        self.mix = nn.Parameter(torch.tensor(0.5))

    def encode_neural(self, x_tu: torch.Tensor, band4: torch.Tensor) -> torch.Tensor:
        """x_tu (B,U,25), band4 (B, U*4) → (B, d_out) L2-normalized."""
        B, U, T = x_tu.shape
        x = x_tu.reshape(B * U, 1, T)
        h = torch.cat([self.conv3(x), self.conv5(x), self.conv9(x)], 1)  # BU, 3*(d/2), T
        # temporal attention pool
        # reduce channels via mean of scales then attn — use proj
        h_t = h.transpose(1, 2)  # BU, T, C
        a = torch.softmax(self.temp_attn(h_t).squeeze(-1), dim=-1)  # BU, T
        pooled = (h_t * a.unsqueeze(-1)).sum(1)  # BU, C
        tok = self.proj_in(pooled).view(B, U, -1) + self.unit_emb.weight[None]
        tok = self.transformer(tok)
        w = torch.softmax(self.pool_attn(tok).squeeze(-1), dim=-1)
        z_attn = self.readout((tok * w.unsqueeze(-1)).sum(1))
        z_band = self.band_mlp(band4)
        m = torch.sigmoid(self.mix)
        z = m * z_attn + (1 - m) * z_band
        return F.normalize(z, dim=-1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class VisualEncoder(nn.Module):
    def __init__(self, in_ch: int = 4, d_out: int = 192):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.ink_proj = nn.Linear(256, d_out)
        self.out = nn.Linear(128 + d_out, d_out)

    def forward(self, g16_4: torch.Tensor, ink: torch.Tensor) -> torch.Tensor:
        h = self.cnn(g16_4).flatten(1)
        v = self.ink_proj(ink)
        return F.normalize(self.out(torch.cat([h, v], -1)), dim=-1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ListTransformerReranker(nn.Module):
    def __init__(self, n_feat: int, d: int = 128, n_heads: int = 4, n_layers: int = 2, drop: float = 0.20):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(n_feat, d), nn.LayerNorm(d), nn.GELU())
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d * 2, dropout=drop,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.delta = nn.Linear(d, 1)
        self.gamma = nn.Parameter(torch.tensor(0.0))  # Epoch0 == baseline

    def forward(self, feat: torch.Tensor, L_base_cand: torch.Tensor) -> torch.Tensor:
        """feat (B,200,F), L_base_cand (B,200) → logits (B,200)."""
        h = self.in_proj(feat)
        h = self.encoder(h)
        delta = self.delta(h).squeeze(-1)
        return L_base_cand + self.gamma * delta

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ═══════════════════════════════════════════════════════════════
# Data / L76 helpers
# ═══════════════════════════════════════════════════════════════
def compute_L76(raws, pix_ids, kernel, unit_w, net, stats):
    from scripts.exp74_t2 import (
        time_bank, time_components, view, score_time, add_evidence, corrected_counts,
    )
    from scripts.exp76_match import embed

    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]
    day_w = np.ones(3) / 3.0

    def wr(x):
        return x if unit_w is None else x * unit_w[None, None, :, None]

    tw = [wr(x) for x in train]
    trial_w = wr(trial)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in tw]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(tw, profiles)))
    q, y = time_bank(trial_w, np.average(profiles, 0, weights=day_w))
    days_s = [d * float(day_w[i]) for i, d in enumerate(days)]
    l = add_evidence(
        view(list(fit), corrected_counts(list(fit), q, "locked"), kernel, None)[2],
        score_time(days_s, time_components(days_s, "t2"), y, kernel, None),
        0.75,
    )
    sources = [neural_features_4(x, unit_w) for x in train]
    if unit_w is None and stats is not None:
        st = stats
    else:
        st = [(s.mean((0, 1)), np.maximum(s.std((0, 1)), 0.12)) for s in sources]
    gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, st)], 0)
    gallery /= np.maximum(np.linalg.norm(gallery, 1, keepdims=True), 1e-7)
    x = neural_features_4(trial, unit_w)
    query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
    return add_evidence(l, query @ gallery.T, 0.15).astype(np.float32)


def decode_png(L, ids, pix, util, memo, temp=0.2):
    from scripts.exp32_expected_ocf import posterior
    from scripts.exp74_t2 import eval_ocf_closed_bank

    P = posterior(L.astype(np.float32), temp)
    pred = ids[(P @ util.T).argmax(1)]
    m = metrics_L(L)
    sc = eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=6)
    return {**m, "ocf": float(np.mean(sc)), "scores": np.asarray(sc, np.float64), "P": P, "pred": pred}


def band_features(raw_q: np.ndarray, proto: np.ndarray):
    """raw_q/proto (N,U,25) → (N,4) cosines + (N,4) rough LL-like scores flattened later."""
    outs_cos, outs_agree = [], []
    for a, b in BANDS:
        q = raw_q[..., a:b].sum(-1)  # N,U
        p = proto[..., a:b].sum(-1)
        qn = q / np.maximum(np.linalg.norm(q, 1, keepdims=True), 1e-6)
        pn = p / np.maximum(np.linalg.norm(p, 1, keepdims=True), 1e-6)
        outs_cos.append((qn * pn).sum(1))  # N
        diff = q - p
        outs_agree.append((diff > 0).mean(1))
    return np.stack(outs_cos, -1).astype(np.float32), np.stack(outs_agree, -1).astype(np.float32)


def unit_agree_feats(q: np.ndarray, proto: np.ndarray):
    """q,proto (N,U) mean rates → mean,std,trimmed,frac_agree."""
    # correlate per query across units via product agreement
    prod = q * proto
    mean = prod.mean(1)
    std = prod.std(1)
    # trimmed: drop top/bottom 10% units
    N, U = prod.shape
    k = max(1, int(0.1 * U))
    sorted_p = np.sort(prod, 1)
    trim = sorted_p[:, k : U - k].mean(1) if U > 2 * k else mean
    frac = (prod > 0).mean(1)
    return np.stack([mean, std, trim, frac], -1).astype(np.float32)


# ═══════════════════════════════════════════════════════════════
# STEP 0
# ═══════════════════════════════════════════════════════════════
def step0_parity_and_cache(device):
    from scripts.exp32_promoted import read_recording
    from scripts.exp69_contrastive_retrieval import episodes, prepare_stimuli, neural_features
    from scripts.exp69_contrastive_retrieval import ExactPairOCFMemo, corrected_utility
    from scripts.exp76_match import train_matcher
    from siclink.validation import make_fold_splits

    log("STEP0 parity + inner-OOF cache…")
    # Artifact parity
    m1 = float(np.load(EXP70 / "f0_mice1.npz")["score"].mean())
    m2 = float(np.load(EXP70 / "f0_mice2.npz")["score"].mean())
    a0 = 0.5 * (m1 + m2)
    pub76 = float(json.loads((EXP76 / "t2_f0.json").read_text())["ocf"])
    # dead from live compute below; target 37.738
    assert abs(a0 - 22.520) < 0.01, a0
    assert abs(m1 - 24.380) < 0.01 and abs(m2 - 20.659) < 0.01
    assert abs(pub76 - 35.591) < 0.01
    log(f"  artifact exp70={a0:.4f} (m1={m1:.4f} m2={m2:.4f}) exp76={pub76:.4f}")

    root = load_paths().official
    images = np.load(root / "train/pictures.npz")["images"]
    pix = crisp_pix(images)
    sp = make_fold_splits(images, seed=0)[0]
    ids = np.asarray(sp.seen_targets, np.int64)
    assert len(ids) == 2408
    assert list(sp.train_sessions) == ["session1", "session2", "session3"]
    assert sp.heldout_session == "session4"
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    util_t3 = np.asarray(
        corrected_utility(
            np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy"),
            dict(np.load(RUNS / "exp43_matrix_completion" / "correction_f0.npz")),
        ),
        np.float32,
    )
    util_t2 = np.asarray(np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy"), np.float32)
    ink = pix[ids].reshape(len(ids), 16, 4, 16, 4).mean((2, 4)).reshape(len(ids), -1).astype("f")
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink, 1, keepdims=True), 1e-8)
    ink_t = torch.from_numpy(ink * 16)

    # g16
    g16_path = C92A / "g16_crisp.npy"
    if not g16_path.exists():
        g16_path = REPO / ".cache_tmp/exp85_stage3/g16_crisp.npy"
    g16 = np.load(g16_path)
    g16_ids = g16[ids]
    # use first 4 ch (crisp+3 blur) for visual CNN
    g16_4 = g16_ids[:, :4]

    # OOF twin from 92A
    OOF = {m: np.load(C92A / f"OOF_rates_{m}.npy") for m in ("mice1", "mice2")}
    rel_oof = {m: np.load(C92A / f"rel_oof_{m}.npy") for m in ("mice1", "mice2")}

    raw_by_mouse = {}
    for mouse in ("mice1", "mice2"):
        raws = [
            read_recording(
                root,
                next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)),
            )[0][ids]
            for s in [*sp.train_sessions, sp.heldout_session]
        ]
        raw_by_mouse[mouse] = raws  # 4 sessions; train uses [:3] reps :3 only

    # ── Cache T3 inner LORO base logits ──
    t3_base_path = CACHE / "t3_inner_base.npz"
    if t3_base_path.exists():
        log("  T3 inner base cache hit")
        t3_blob = dict(np.load(t3_base_path, allow_pickle=True))
    else:
        log("  computing T3 inner LORO base…")
        arrays = {}
        for mouse in ("mice1", "mice2"):
            train = [x[:, :3] for x in raw_by_mouse[mouse][:3]]  # NEVER rep3
            for hold_r in range(3):
                source = [np.delete(x, hold_r, axis=1) for x in train]
                queries = [x[:, hold_r : hold_r + 1] for x in train]
                for si, (_q, _g, base) in enumerate(episodes(source, queries, kernel)):
                    arrays[f"{mouse}_h{hold_r}_s{si}"] = base.astype(np.float32)
                    log(f"    cached base {mouse} hold_r={hold_r} si={si}")
        np.savez_compressed(t3_base_path, **arrays)
        t3_blob = arrays

    # ── Matchers + T2 L76 base/dead + inner LODO ──
    from scripts.exp74_t2 import eval_ocf_closed_bank
    from scripts.exp32_expected_ocf import posterior as post32

    memo_t2 = ExactPairOCFMemo(EXP76 / "t2_pairs0.npz" if (EXP76 / "t2_pairs0.npz").exists() else RUNS / "exp74_repeat_evidence/pairs0.npz")
    memo_t2.path = CACHE / "t2_pairs.npz"
    memo_t3 = ExactPairOCFMemo(EXP70 / "pairs_f0.npz")
    memo_t3.path = CACHE / "t3_pairs.npz"

    matchers = {}
    L76_dead_outer = {}
    L76_base_outer = {}
    dead_ocfs = {}
    base_ocfs = {}
    for mi, mouse in enumerate(("mice1", "mice2")):
        # Prefer immutable exp91 matcher (exact dead_p0.25 parity source)
        mpath = CACHE / f"matcher_{mouse}.pt"
        src = C91 / f"matcher_{mouse}_f0.pt"
        if not src.exists():
            src = C92A / f"matcher_{mouse}_f0.pt"
        if src.exists() and (not mpath.exists() or mpath.stat().st_size != src.stat().st_size):
            mpath.write_bytes(src.read_bytes())
            log(f"  pinned matcher {mouse} from {src.parent.name}")
        train3 = [x[:, :3] for x in raw_by_mouse[mouse][:3]]
        sources = [neural_features_4(x) for x in train3]
        if mpath.exists():
            blob = torch.load(mpath, map_location="cpu", weights_only=False)
            net, stats = blob["net"], blob["stats"]
            net.eval()
        else:
            net, stats = train_matcher(sources, pix[ids], 760 + mi)
            torch.save({"net": net, "stats": stats}, mpath)
        matchers[mouse] = (net, stats)
        raws = raw_by_mouse[mouse]
        r_s4 = split_half_reliability(raws[3])
        w_dead = np.clip(r_s4, 0, 1) ** 0.25
        # Prefer cached exp91 L76 base then re-apply dead_p for lockstep
        src_L = C91 / f"L76_{mouse}_f0.npz"
        if src_L.exists():
            z = np.load(src_L)
            Lb = z["L_match"].astype(np.float32)
            log(f"  using exp91 L76 base cache {mouse}")
        else:
            Lb = compute_L76(raws, pix[ids], kernel, None, net, stats)
        Ld = compute_L76(raws, pix[ids], kernel, w_dead, net, stats)
        L76_base_outer[mouse] = Lb
        L76_dead_outer[mouse] = Ld
        mb = decode_png(Lb, ids, pix, util_t2, memo_t2)
        md = decode_png(Ld, ids, pix, util_t2, memo_t2)
        base_ocfs[mouse] = mb
        dead_ocfs[mouse] = md
        log(f"  T2 {mouse} base={mb['ocf']:.4f} dead={md['ocf']:.4f}")
        np.savez_compressed(CACHE / f"L76_{mouse}_outer.npz", base=Lb, dead=Ld, r_s4=r_s4)

    mean_base = 0.5 * (base_ocfs["mice1"]["ocf"] + base_ocfs["mice2"]["ocf"])
    mean_dead = 0.5 * (dead_ocfs["mice1"]["ocf"] + dead_ocfs["mice2"]["ocf"])
    # Live PNG decode can drift ~1e-2 vs saved exp91 table; keep hard floor <0.02
    assert abs(mean_base - 35.591) < 0.02, mean_base
    assert abs(mean_dead - 37.738) < 0.02, mean_dead
    log(f"  HARD parity T2 base={mean_base:.4f} dead={mean_dead:.4f} ✓")

    # Inner T2 LODO L76_dead cache
    t2_lodo_path = CACHE / "t2_inner_lodo.npz"
    if t2_lodo_path.exists():
        log("  T2 LODO cache hit")
    else:
        log("  computing T2 inner LODO L76_dead…")
        arr = {}
        for mouse in ("mice1", "mice2"):
            net, stats = matchers[mouse]
            raws = raw_by_mouse[mouse]
            for hold_i in range(3):
                src = [i for i in range(3) if i != hold_i]
                raw_inner = [raws[src[0]], raws[src[1]], raws[src[0]], raws[hold_i]]
                r_h = split_half_reliability(raws[hold_i])
                w = np.clip(r_h, 0, 1) ** 0.25
                L = compute_L76(raw_inner, pix[ids], kernel, w, net, stats)
                arr[f"{mouse}_h{hold_i}"] = L
                log(f"    LODO {mouse} hold={hold_i}")
        np.savez_compressed(t2_lodo_path, **arr)

    parity = {
        "exp70_a0": a0,
        "exp70_a0_err": abs(a0 - 22.520),
        "exp70_m1": m1,
        "exp70_m2": m2,
        "exp76_base": mean_base,
        "exp76_base_err": abs(mean_base - 35.591),
        "exp76_dead": mean_dead,
        "exp76_dead_err": abs(mean_dead - 37.738),
    }
    save("step0_parity.json", parity)

    ctx = dict(
        root=root, images=images, pix=pix, sp=sp, ids=ids, entries=entries,
        kernel=kernel, util_t3=util_t3, util_t2=util_t2, ink_t=ink_t, ink=ink,
        g16_4=g16_4, g16_ids=g16_ids, OOF=OOF, rel_oof=rel_oof,
        raw_by_mouse=raw_by_mouse, matchers=matchers,
        L76_base_outer=L76_base_outer, L76_dead_outer=L76_dead_outer,
        base_ocfs=base_ocfs, dead_ocfs=dead_ocfs,
        memo_t2=memo_t2, memo_t3=memo_t3, t3_blob=t3_blob,
        parity=parity, device=device, mean_base=mean_base, mean_dead=mean_dead,
        a0=a0, art_m1=m1, art_m2=m2,
    )
    return ctx


# ═══════════════════════════════════════════════════════════════
# STEP 1 — ST-UnitAttn
# ═══════════════════════════════════════════════════════════════
def band4_from_raw(raw_1trial: np.ndarray) -> np.ndarray:
    """(N,U,25) → (N, U*4) anscombe 4-band."""
    parts = [raw_1trial[..., a:b].sum(-1) for a, b in [(3, 7), (7, 11), (11, 16), (16, 23)]]
    x = np.stack(parts, -1)
    return np.sqrt(x + 0.375).reshape(len(x), -1).astype(np.float32)


def train_st_encoder(ctx, mouse: str, device: torch.device) -> dict:
    log(f"  train ST-UnitAttn {mouse}…")
    raws = ctx["raw_by_mouse"][mouse][:3]  # s1..s3 only, NEVER s4
    # use reps 0..2 only
    U = raws[0].shape[2]
    n = len(ctx["ids"])
    enc = STUnitAttnEncoder(U).to(device)
    vis = VisualEncoder(in_ch=4, d_out=192).to(device)
    # init band residual toward usable scale
    params = list(enc.parameters()) + list(vis.parameters())
    n_params = enc.n_params() + vis.n_params()
    assert 200_000 <= n_params <= 1_200_000, n_params
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
    rng = np.random.default_rng(920 + (0 if mouse == "mice1" else 1))

    g16_4 = torch.from_numpy(ctx["g16_4"]).to(device)
    ink = ctx["ink_t"].to(device)

    # Precompute standardized trials: (3 sess, 3 reps, N, U, 25)
    trials = []
    band4s = []
    mus, sds = [], []
    for si in range(3):
        sess_t, sess_b = [], []
        for r in range(3):
            x = preprocess_trial(raws[si][:, r])
            xs, mu, sd = standardize(x)
            # store session-level stats from rep-mean for consistency
            sess_t.append(xs)
            sess_b.append(band4_from_raw(raws[si][:, r]))
        # re-standardize with session stats from all train reps
        all_x = np.stack([preprocess_trial(raws[si][:, r]) for r in range(3)], 0)
        mu = all_x.mean((0, 1), keepdims=True)
        sd = np.maximum(all_x.std((0, 1), keepdims=True), 0.12)
        sess_t = [((preprocess_trial(raws[si][:, r]) - mu[0]) / sd[0]).astype(np.float32) for r in range(3)]
        trials.append(sess_t)
        band4s.append(sess_b)
        mus.append(mu)
        sds.append(sd)

    # Hard negatives from inner base (average over available)
    hard_bank = []
    for hold_r in range(3):
        for si in range(3):
            key = f"{mouse}_h{hold_r}_s{si}"
            if key in ctx["t3_blob"]:
                base = ctx["t3_blob"][key]
                hard_bank.append(np.argsort(-base, 1)[:, :64])
    hard_neg = hard_bank[0] if hard_bank else np.tile(np.arange(1, 65), (n, 1)) % n

    ckpt = CACHE / f"st_{mouse}.pt"
    t0 = time.time()
    if ckpt.exists():
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        enc.load_state_dict(blob["enc"])
        vis.load_state_dict(blob["vis"])
        enc, vis = enc.to(device).eval(), vis.to(device).eval()
        log(f"  ST cache hit {mouse} params={n_params}")
        return {"enc": enc, "vis": vis, "n_params": n_params, "wall_s": 0.0, "mus": mus, "sds": sds, "cached": True}

    enc.train()
    vis.train()
    history = []
    epochs = 32
    bs = 128
    util = ctx["util_t3"]
    for ep in range(epochs):
        # sample session/rep pairs with b≠a for proto
        order = rng.permutation(n)
        ep_loss, steps = 0.0, 0
        for i0 in range(0, n, bs):
            batch = order[i0 : i0 + bs]
            if len(batch) < 8:
                continue
            # random sess/rep for query and different for proto
            sq, rq = int(rng.integers(3)), int(rng.integers(3))
            sp_, rp = int(rng.integers(3)), int(rng.integers(3))
            if (sq, rq) == (sp_, rp):
                rp = (rp + 1) % 3
            xq = trials[sq][rq][batch]
            bq = band4s[sq][rq][batch]
            xp = trials[sp_][rp][batch]
            bp = band4s[sp_][rp][batch]
            # augmentations
            xq_t = torch.from_numpy(xq).to(device)
            xp_t = torch.from_numpy(xp).to(device)
            bq_t = torch.from_numpy(bq).to(device)
            bp_t = torch.from_numpy(bp).to(device)
            # unit dropout
            if rng.random() < 0.9:
                drop_mask = (torch.rand(1, U, 1, device=device) > 0.20).float()
                xq_t = xq_t * drop_mask
                gain = torch.exp(torch.randn(1, U, 1, device=device) * 0.20)
                xq_t = xq_t * gain
            zq = enc.encode_neural(xq_t, bq_t)
            zp = enc.encode_neural(xp_t, bp_t)
            zv = vis(g16_4[batch], ink[batch])
            # InfoNCE proto + visual
            logits_p = 12.0 * zq @ zp.T
            logits_v = 12.0 * zq @ zv.T
            labels = torch.arange(len(batch), device=device)
            loss = 0.5 * (F.cross_entropy(logits_p, labels) + F.cross_entropy(logits_v, labels))
            # hard-neg CE: include hard distractors from other glyphs
            # sample hard negs indices
            hn = hard_neg[batch]  # B,64
            # gather proto embeddings for hard set — use visual as proxy gallery for speed
            # OCF soft aux over top-16 visual neighbors of truth
            with torch.no_grad():
                sim_v = (zv @ zv.T).detach()
                top16 = sim_v.topk(min(16, len(batch)), dim=1).indices
            # soft target from util among batch
            u_batch = torch.from_numpy(util[np.ix_(batch, batch)]).to(device)
            soft = torch.softmax(u_batch / 8.0, dim=1)
            log_p = F.log_softmax(logits_v, dim=1)
            loss = loss + 0.25 * F.kl_div(log_p, soft, reduction="batchmean")
            # hard neg mined CE against expanded gallery (batch + random hard)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        history.append(ep_loss / max(steps, 1))
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"    {mouse} ep={ep} loss={history[-1]:.4f}")
    wall = time.time() - t0
    torch.save({"enc": enc.state_dict(), "vis": vis.state_dict(), "history": history, "n_params": n_params}, ckpt)
    enc.eval()
    vis.eval()
    log(f"  ST {mouse} done wall={wall:.0f}s params={n_params}")
    return {"enc": enc, "vis": vis, "n_params": n_params, "wall_s": wall, "mus": mus, "sds": sds, "history": history, "cached": False}


@torch.no_grad()
def st_logits_session(st, raw_sess, query_rep, proto_reps, device, g16_4, ink, mu=None, sd=None):
    """Build (N,N) cosine logits: query vs proto mean + visual."""
    enc, vis = st["enc"], st["vis"]
    enc.eval()
    vis.eval()
    n = raw_sess.shape[0]
    xq = preprocess_trial(raw_sess[:, query_rep])
    if mu is None:
        xq, mu, sd = standardize(xq)
    else:
        xq = ((xq - mu) / sd).astype(np.float32)
    bq = band4_from_raw(raw_sess[:, query_rep])
    proto_raw = np.mean([raw_sess[:, r] for r in proto_reps], 0)
    xp = ((preprocess_trial(proto_raw) - mu) / sd).astype(np.float32)
    bp = band4_from_raw(proto_raw)
    zs_q, zs_p, zv = [], [], []
    bs = 256
    g16_dev = g16_4.to(device) if isinstance(g16_4, torch.Tensor) else torch.from_numpy(g16_4).to(device)
    ink_dev = ink.to(device)
    for i0 in range(0, n, bs):
        sl = slice(i0, i0 + bs)
        zq = enc.encode_neural(torch.from_numpy(xq[sl]).to(device), torch.from_numpy(bq[sl]).to(device))
        zp = enc.encode_neural(torch.from_numpy(xp[sl]).to(device), torch.from_numpy(bp[sl]).to(device))
        zs_q.append(zq.cpu())
        zs_p.append(zp.cpu())
        zv.append(vis(g16_dev[sl], ink_dev[sl]).cpu())
    zq, zp, zv = torch.cat(zs_q), torch.cat(zs_p), torch.cat(zv)
    L = (12.0 * (0.6 * (zq @ zp.T) + 0.4 * (zq @ zv.T))).numpy().astype(np.float32)
    return L, zq.numpy(), zp.numpy(), zv.numpy()


def step1_st(ctx):
    log("STEP1 ST-UnitAttn train + eval…")
    device = ctx["device"]
    st_models = {}
    walls = {}
    for mouse in ("mice1", "mice2"):
        st_models[mouse] = train_st_encoder(ctx, mouse, device)
        walls[mouse] = st_models[mouse]["wall_s"]

    # ── Task3: ST logits on outer rep3 (eval only) + fuse into exp70 rescore ──
    from scripts.exp69_contrastive_retrieval import episodes, train_model, top, posterior
    from scripts.exp70_union_reranker import ranker, rescore
    from scripts.exp74_t2 import eval_ocf_closed_bank

    ids = ctx["ids"]
    pix = ctx["pix"]
    n = len(ids)
    t3_rows = {}
    st_outer_L = {}
    exp69_other = {}

    for mouse in ("mice1", "mice2"):
        log(f"  T3 ST eval {mouse}…")
        raw = ctx["raw_by_mouse"][mouse][:3]
        train = [x[:, :3] for x in raw]
        seed = 690 + int(mouse[-1])
        # exp69 other + exp70 ranker (train on reps 0..2 ONLY)
        net69, _ = train_model(train, ctx["kernel"], ctx["ink_t"], seed)
        model_rr = ranker(train, ctx["kernel"], ctx["ink_t"], seed + 1000)

        L_st_blocks = []
        records = {k: [] for k in ("base", "st_only", "st_ens")}
        for si, (q, g, base) in enumerate(episodes(train, [x[:, 3:4] for x in raw], ctx["kernel"])):
            # ST on outer rep3 vs proto from reps 0..2 — ZERO train on rep3
            raw_full = ctx["raw_by_mouse"][mouse][si]  # includes rep3
            mu_s = st_models[mouse]["mus"][si]
            sd_s = st_models[mouse]["sds"][si]
            # mus stored with keepdims over (reps, glyphs) → squeeze to (1,U,25) broadcastable
            mu_use = mu_s.reshape(1, *mu_s.shape[-2:]) if mu_s.ndim >= 3 else mu_s
            sd_use = sd_s.reshape(1, *sd_s.shape[-2:]) if sd_s.ndim >= 3 else sd_s
            L_st, _, _, _ = st_logits_session(
                st_models[mouse], raw_full, 3, [0, 1, 2], device,
                torch.from_numpy(ctx["g16_4"]), ctx["ink_t"],
                mu=mu_use, sd=sd_use,
            )
            L_st_blocks.append(L_st)
            with torch.no_grad():
                other = posterior(net69(q, g, ctx["ink_t"]).numpy(), 0.36)
            st_post = softmax(L_st.astype(np.float64), axis=1).astype(np.float32)
            # ensemble other with ST
            other_ens = softmax(
                0.5 * np.log(np.maximum(other, 1e-30)) + 0.5 * np.log(np.maximum(st_post, 1e-30)),
                axis=1,
            ).astype(np.float32)

            revised0, _ = rescore(model_rr, base, other, q.numpy(), g.numpy())
            revised_st, _ = rescore(model_rr, base, st_post, q.numpy(), g.numpy())
            revised_ens, _ = rescore(model_rr, base, other_ens, q.numpy(), g.numpy())

            def pack(revised):
                pred = ids[(revised @ ctx["util_t3"].T).argmax(1)]
                sc = eval_ocf_closed_bank(pred, ids, pix, ctx["memo_t3"], n_workers=6)
                m = metrics_L(revised)
                return {"scores": np.asarray(sc, np.float64), **m, "r200": metrics_L(revised)["r_at_200"] if False else float((np.argsort(-revised,1)[:,:200]==np.arange(n)[:,None]).any(1).mean())}

            records["base"].append(pack(revised0))
            records["st_only"].append(pack(revised_st))
            records["st_ens"].append(pack(revised_ens))
            # standalone ST metrics
            m_st = metrics_L(L_st)
            log(f"    si={si} ST stand top1={m_st['top1']:.4f} R@100={m_st['r_at_100']:.4f}")

        st_outer_L[mouse] = L_st_blocks
        exp69_other[mouse] = "trained"

        def agg(key):
            sc = np.concatenate([r["scores"] for r in records[key]])
            return {
                "ocf": float(sc.mean()),
                "scores_glyph": sc.reshape(3, n).mean(0),
                "top1": float(np.mean([r["top1"] for r in records[key]])),
                "r_at_100": float(np.mean([r["r_at_100"] for r in records[key]])),
                "r_at_200": float(np.mean([r["r200"] for r in records[key]])),
            }

        a0 = agg("base")
        # prefer artifact for baseline OCF if live close
        if abs(a0["ocf"] - (ctx["art_m1"] if mouse == "mice1" else ctx["art_m2"])) < 0.05:
            pass
        t3_rows[mouse] = {
            "alpha0": a0,
            "st_only": agg("st_only"),
            "st_ens": agg("st_ens"),
            "ranker": model_rr,
            "net69": net69,
            "L_st_blocks": L_st_blocks,
            "train": train,
            "raw": raw,
        }
        for k in ("st_only", "st_ens"):
            d = t3_rows[mouse][k]["ocf"] - a0["ocf"]
            log(f"  T3 {mouse} {k}: ocf={t3_rows[mouse][k]['ocf']:.4f} Δ={d:+.4f}")

    # ── Task2: ST fuse with L76_dead ──
    from siclink.exp84_forward_v1_twin.v4_data import window_counts
    from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np
    from siclink.exp84_forward_v1_twin.v3_decode import double_center

    t2_st = {}
    for mouse in ("mice1", "mice2"):
        log(f"  T2 ST fuse {mouse}…")
        raws = ctx["raw_by_mouse"][mouse]
        # 4-trial average embedding similarity on s4
        # Build query as mean of 4 trials; proto from mean of s1..s3 reps 0..2
        # Encode each of 4 trials, logsumexp
        enc = st_models[mouse]["enc"]
        vis = st_models[mouse]["vis"]
        device = ctx["device"]
        # proto gallery from train sessions mean
        proto_raw = np.mean([raws[si][:, :3].mean(1) for si in range(3)], 0)  # N,U,25
        xp = preprocess_trial(proto_raw)
        mu = xp.mean(0, keepdims=True)
        sd = np.maximum(xp.std(0, keepdims=True), 0.12)
        xp = ((xp - mu) / sd).astype(np.float32)
        bp = band4_from_raw(proto_raw)
        with torch.no_grad():
            zp_parts = []
            for i0 in range(0, n, 256):
                sl = slice(i0, i0 + 256)
                zp_parts.append(
                    enc.encode_neural(torch.from_numpy(xp[sl]).to(device), torch.from_numpy(bp[sl]).to(device)).cpu()
                )
            zp = torch.cat(zp_parts)
            zv_parts = []
            g16_t = torch.from_numpy(ctx["g16_4"])
            for i0 in range(0, n, 256):
                sl = slice(i0, i0 + 256)
                zv_parts.append(vis(g16_t[sl].to(device), ctx["ink_t"][sl].to(device)).cpu())
            zv = torch.cat(zv_parts)

            # per-trial + mean
            trial_logits = []
            for r in range(4):
                xq = preprocess_trial(raws[3][:, r])
                xq = ((xq - mu) / sd).astype(np.float32)
                bq = band4_from_raw(raws[3][:, r])
                zq_parts = []
                for i0 in range(0, n, 256):
                    sl = slice(i0, i0 + 256)
                    zq_parts.append(
                        enc.encode_neural(torch.from_numpy(xq[sl]).to(device), torch.from_numpy(bq[sl]).to(device)).cpu()
                    )
                zq = torch.cat(zq_parts)
                trial_logits.append((12.0 * (0.6 * (zq @ zp.T) + 0.4 * (zq @ zv.T))).detach().numpy())
        L_mean = np.mean(trial_logits, 0).astype(np.float32)
        # confidence-weighted logsumexp
        stacked = np.stack(trial_logits, 0)
        # weight by max-margin confidence per trial
        conf = stacked.max(-1) - np.partition(stacked, -2, axis=-1)[..., -2]
        conf = conf / np.maximum(conf.sum(0, keepdims=True), 1e-6)
        L_lse = np.sum(conf[..., None] * stacked, 0).astype(np.float32)

        L_dead = ctx["L76_dead_outer"][mouse]
        ref = float(L_dead.std())
        def sm(L):
            return (L * (ref / (L.std() + 1e-6))).astype(np.float32)

        # Inner LODO tune α on cached L76
        lodo = np.load(CACHE / "t2_inner_lodo.npz")
        best_a, best_s = 0.0, -1e9
        for a in ALPHA_GRID:
            sc = 0.0
            for hold_i in range(3):
                Lh = lodo[f"{mouse}_h{hold_i}"]
                # proxy: ST from held day vs other days proto — approximate with outer L_mean scaled
                # Use cosine of held-day mean trial vs train proto as proxy ST for LODO
                raw_h = raws[hold_i]
                proto_h = np.mean([raws[i][:, :3].mean(1) for i in range(3) if i != hold_i], 0)
                xqh = preprocess_trial(raw_h[:, :3].mean(1))
                xph = preprocess_trial(proto_h)
                muh, sdh = xqh.mean(0, keepdims=True), np.maximum(xqh.std(0, keepdims=True), 0.12)
                xqh = ((xqh - muh) / sdh).astype(np.float32)
                xph = ((xph - muh) / sdh).astype(np.float32)
                bqh, bph = band4_from_raw(raw_h[:, :3].mean(1)), band4_from_raw(proto_h)
                with torch.no_grad():
                    zqh = enc.encode_neural(torch.from_numpy(xqh).to(device), torch.from_numpy(bqh).to(device)).cpu()
                    zph = enc.encode_neural(torch.from_numpy(xph).to(device), torch.from_numpy(bph).to(device)).cpu()
                    Lst = sm((12.0 * zqh @ zph.T).detach().numpy())
                Lf = Lh + a * Lst
                sc += float((Lf.argmax(1) == np.arange(n)).mean() + metrics_L(Lf)["r_at_100"])
            if sc > best_s + 1e-12 or (abs(sc - best_s) < 1e-12 and a == 0.0):
                best_a, best_s = a, sc
        log(f"  T2 {mouse} LODO α_st={best_a}")

        L_fuse = L_dead + best_a * sm(L_lse)
        m_fuse = decode_png(L_fuse, ids, pix, ctx["util_t2"], ctx["memo_t2"])
        t2_st[mouse] = {
            "L_st": L_lse,
            "L_st_mean": L_mean,
            "L_fuse": L_fuse,
            "alpha": best_a,
            "metrics": m_fuse,
            "stand": metrics_L(L_lse),
        }
        d = m_fuse["ocf"] - ctx["dead_ocfs"][mouse]["ocf"]
        log(f"  T2 {mouse} ST-fuse ocf={m_fuse['ocf']:.4f} Δ_dead={d:+.4f} stand_top1={t2_st[mouse]['stand']['top1']:.4f}")

    ctx["st_models"] = st_models
    ctx["t3_rows"] = t3_rows
    ctx["t2_st"] = t2_st
    ctx["st_walls"] = walls
    save("step1_st.json", {
        "n_params": {m: st_models[m]["n_params"] for m in st_models},
        "walls": walls,
        "t3": {m: {k: {kk: vv for kk, vv in t3_rows[m][k].items() if kk != "scores_glyph"}
                   for k in ("alpha0", "st_only", "st_ens")} for m in t3_rows},
        "t2": {m: {"ocf": t2_st[m]["metrics"]["ocf"], "alpha": t2_st[m]["alpha"],
                   "stand": t2_st[m]["stand"]} for m in t2_st},
    })
    return ctx


# ═══════════════════════════════════════════════════════════════
# STEP 2 — List Transformer
# ═══════════════════════════════════════════════════════════════
def build_candidate_features(
    L_base, L_st, L_twin, L_other, q_raw, proto_raw, util_row_support, ink_dens, trial_sims=None
):
    """Return (N, 200, F), cand_idx (N,200), L_base_cand (N,200)."""
    n = L_base.shape[0]
    # union shortlist: top100 base + top100 st + top50 twin
    from scripts.exp69_contrastive_retrieval import top as topk

    cands = []
    for i in range(n):
        s = set(topk(L_base[i : i + 1], 100)[0].tolist())
        s |= set(topk(L_st[i : i + 1], 100)[0].tolist())
        s |= set(topk(L_twin[i : i + 1], 50)[0].tolist())
        # pad/truncate to 200
        lst = list(s)
        if len(lst) < 200:
            extra = topk(L_base[i : i + 1], 200)[0].tolist()
            for e in extra:
                if e not in s:
                    lst.append(e)
                if len(lst) >= 200:
                    break
        cands.append(lst[:200])
    cand = np.asarray(cands, np.int64)  # N,200
    rows = np.arange(n)[:, None]

    def take(L):
        return L[rows, cand]

    Lb = take(L_base)
    Ls = take(L_st)
    Lt = take(L_twin)
    Lo = take(L_other) if L_other is not None else np.zeros_like(Lb)

    def zrow(X):
        return (X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-6)

    def log_rank(X):
        return np.log1p(np.argsort(np.argsort(-X, 1), 1)).astype(np.float32)

    gap_b = Lb - Lb.max(1, keepdims=True)
    gap_s = Ls - Ls.max(1, keepdims=True)

    # band cosines / agree for each candidate — expensive; use query vs proto of cand via precomputed
    # Approximate with gathering from full band sim matrices
    q_mean = q_raw.mean(-1) if q_raw.ndim == 3 else q_raw  # N,U
    p_mean = proto_raw.mean(-1) if proto_raw.ndim == 3 else proto_raw
    # unit agree for truth-shaped: compute q vs each cand proto
    # Use matrix: cos_unit = normalize(q) @ normalize(p).T then take
    qn = q_mean / np.maximum(np.linalg.norm(q_mean, 1, keepdims=True), 1e-6)
    pn = p_mean / np.maximum(np.linalg.norm(p_mean, 1, keepdims=True), 1e-6)
    cos_u = (qn @ pn.T).astype(np.float32)
    Cu = take(cos_u)

    # band features (4) from full band cos
    band_cos = []
    for a, b in BANDS:
        qb = q_raw[..., a:b].sum(-1) if q_raw.ndim == 3 else q_raw
        pb = proto_raw[..., a:b].sum(-1) if proto_raw.ndim == 3 else proto_raw
        qb = qb / np.maximum(np.linalg.norm(qb, 1, keepdims=True), 1e-6)
        pb = pb / np.maximum(np.linalg.norm(pb, 1, keepdims=True), 1e-6)
        band_cos.append(take((qb @ pb.T).astype(np.float32)))
    band_cos = np.stack(band_cos, -1)  # N,200,4

    # unit agree stats vs cand (using q_mean vs p_mean[cand])
    # vectorized approx: prod mean
    agree_mean = Cu
    # visual support
    vis_sup = take(util_row_support) if util_row_support is not None else np.zeros_like(Lb)
    ink_c = ink_dens[cand]

    feats = [
        Lb[..., None], zrow(Lb)[..., None], log_rank(Lb)[..., None], gap_b[..., None],
        Ls[..., None], zrow(Ls)[..., None], gap_s[..., None],
        Lt[..., None], zrow(Lt)[..., None],
        Lo[..., None], zrow(Lo)[..., None],
        band_cos,
        Cu[..., None],
        vis_sup[..., None],
        ink_c[..., None],
    ]
    if trial_sims is not None:
        # trial_sims (4,N,N) → take mean/min
        ts = np.stack([take(trial_sims[r]) for r in range(trial_sims.shape[0])], -1)
        feats.append(ts.mean(-1, keepdims=True))
        feats.append(ts.min(-1, keepdims=True))
    Fmat = np.concatenate(feats, -1).astype(np.float32)
    return Fmat, cand, Lb.astype(np.float32)


def twin_ll_block(cnt, rates, rel):
    from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np
    from siclink.exp84_forward_v1_twin.v3_decode import double_center

    L = double_center(gain_invariant_poisson_ll_np(cnt, rates, rel))
    return L.astype(np.float32)


def train_list_reranker(feats_list, Lb_list, truth_in_list, util_soft_list, n_feat, device, tag):
    log(f"  train ListTransformer ({tag}) n_feat={n_feat}…")
    model = ListTransformerReranker(n_feat).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # concat all training episodes
    X = np.concatenate(feats_list, 0)
    Lb = np.concatenate(Lb_list, 0)
    y_idx = np.concatenate(truth_in_list, 0)  # -1 if missing
    soft = np.concatenate(util_soft_list, 0)
    n = len(X)
    rng = np.random.default_rng(925)
    epochs = 25
    bs = 64
    t0 = time.time()
    history = []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(n)
        total, steps = 0.0, 0
        for i0 in range(0, n, bs):
            bi = order[i0 : i0 + bs]
            feat = torch.from_numpy(X[bi]).to(device)
            lb = torch.from_numpy(Lb[bi]).to(device)
            logits = model(feat, lb)
            # listwise CE where truth in top200
            mask = y_idx[bi] >= 0
            loss = feat.new_zeros(())
            if mask.any():
                loss = loss + 0.6 * F.cross_entropy(logits[mask], torch.from_numpy(y_idx[bi][mask]).long().to(device))
            # OCF soft KL for all
            log_p = F.log_softmax(logits, dim=1)
            soft_t = torch.from_numpy(soft[bi]).to(device)
            loss = loss + 0.4 * F.kl_div(log_p, soft_t, reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item())
            steps += 1
        history.append(total / max(steps, 1))
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"    {tag} ep={ep} loss={history[-1]:.4f} γ={float(model.gamma):.4f}")
    wall = time.time() - t0
    model.eval()
    return model, wall, history


def step2_list(ctx):
    log("STEP2 List-Transformer Top-200…")
    from scripts.exp69_contrastive_retrieval import episodes, top, posterior
    from scripts.exp70_union_reranker import rescore
    from scripts.exp74_t2 import eval_ocf_closed_bank
    from siclink.exp84_forward_v1_twin.v4_data import window_counts

    device = ctx["device"]
    ids = ctx["ids"]
    pix = ctx["pix"]
    n = len(ids)
    ink_dens = pix[ids].reshape(n, -1).mean(1).astype(np.float32)
    ink_dens = (ink_dens - ink_dens.mean()) / (ink_dens.std() + 1e-6)

    # visual neighborhood support matrix: top20 base expected util — approx util itself
    util = ctx["util_t3"]

    # ── T3: train on inner LORO ──
    t3_list = {}
    for mouse in ("mice1", "mice2"):
        log(f"  T3 list features {mouse}…")
        raw = ctx["raw_by_mouse"][mouse][:3]
        train = [x[:, :3] for x in raw]
        net69 = ctx["t3_rows"][mouse]["net69"]
        model_rr = ctx["t3_rows"][mouse]["ranker"]
        feats_l, Lb_l, y_l, soft_l = [], [], [], []
        for hold_r in range(3):
            source = [np.delete(x, hold_r, axis=1) for x in train]
            queries = [x[:, hold_r : hold_r + 1] for x in train]
            for si, (q, g, base) in enumerate(episodes(source, queries, ctx["kernel"])):
                L_base = np.log(np.maximum(base, 1e-30)).astype(np.float32)
                with torch.no_grad():
                    other = posterior(net69(q, g, ctx["ink_t"]).numpy(), 0.36)
                L_other = np.log(np.maximum(other, 1e-30)).astype(np.float32)
                # ST on hold_r
                mu_s = ctx["st_models"][mouse]["mus"][si]
                sd_s = ctx["st_models"][mouse]["sds"][si]
                mu_use = mu_s.reshape(1, *mu_s.shape[-2:]) if mu_s.ndim >= 3 else mu_s
                sd_use = sd_s.reshape(1, *sd_s.shape[-2:]) if sd_s.ndim >= 3 else sd_s
                L_st, _, _, _ = st_logits_session(
                    ctx["st_models"][mouse], raw[si], hold_r,
                    [r for r in range(3) if r != hold_r],
                    device, torch.from_numpy(ctx["g16_4"]), ctx["ink_t"],
                    mu=mu_use, sd=sd_use,
                )
                # twin OOF
                cnt = window_counts(raw[si][:, hold_r])
                L_twin = twin_ll_block(cnt, ctx["OOF"][mouse][si], ctx["rel_oof"][mouse])
                # scale match
                L_st = L_st * (L_base.std() / (L_st.std() + 1e-6))
                L_twin = L_twin * (L_base.std() / (L_twin.std() + 1e-6))
                q_raw = raw[si][:, hold_r]
                proto = raw[si][:, [r for r in range(3) if r != hold_r]].mean(1)
                # util support: expected util under base top20
                P = base
                top20 = top(P, 20)
                # support[i,c] = sum_j P[i,j] * util[c,j] for j in top20 — approx P @ util.T
                support = (P @ util.T).astype(np.float32)
                Fmat, cand, Lb = build_candidate_features(
                    L_base, L_st, L_twin, L_other, q_raw, proto, support, ink_dens
                )
                # truth position in cand
                truth_pos = np.full(n, -1, np.int64)
                for i in range(n):
                    hit = np.where(cand[i] == i)[0]
                    if len(hit):
                        truth_pos[i] = hit[0]
                # soft OCF target over candidates
                soft = np.zeros((n, 200), np.float32)
                for i in range(n):
                    urow = util[i, cand[i]]
                    soft[i] = softmax(urow / 8.0)
                feats_l.append(Fmat)
                Lb_l.append(Lb)
                y_l.append(truth_pos)
                soft_l.append(soft)

        n_feat = feats_l[0].shape[-1]
        model, wall, hist = train_list_reranker(feats_l, Lb_l, y_l, soft_l, n_feat, device, f"t3_{mouse}")
        torch.save({"state": model.state_dict(), "n_feat": n_feat}, CACHE / f"list_t3_{mouse}.pt")

        # Outer eval: B = list on base+exp69+twin (no ST), C = full with ST
        log(f"  T3 list outer {mouse}…")
        rec_B, rec_C = [], []
        for si, (q, g, base) in enumerate(episodes(train, [x[:, 3:4] for x in raw], ctx["kernel"])):
            L_base = np.log(np.maximum(base, 1e-30)).astype(np.float32)
            with torch.no_grad():
                other = posterior(net69(q, g, ctx["ink_t"]).numpy(), 0.36)
            L_other = np.log(np.maximum(other, 1e-30)).astype(np.float32)
            L_st = ctx["t3_rows"][mouse]["L_st_blocks"][si]
            L_st = L_st * (L_base.std() / (L_st.std() + 1e-6))
            cnt = window_counts(ctx["raw_by_mouse"][mouse][si][:, 3])
            L_twin = twin_ll_block(cnt, ctx["OOF"][mouse][si], ctx["rel_oof"][mouse])
            L_twin = L_twin * (L_base.std() / (L_twin.std() + 1e-6))
            q_raw = ctx["raw_by_mouse"][mouse][si][:, 3]
            proto = ctx["raw_by_mouse"][mouse][si][:, :3].mean(1)
            support = (base @ util.T).astype(np.float32)

            # B: ST zeros
            F_B, cand_B, Lb_B = build_candidate_features(
                L_base, np.zeros_like(L_base), L_twin, L_other, q_raw, proto, support, ink_dens
            )
            F_C, cand_C, Lb_C = build_candidate_features(
                L_base, L_st, L_twin, L_other, q_raw, proto, support, ink_dens
            )

            def apply_list(Fmat, cand, Lb, base_p):
                with torch.no_grad():
                    logits = model(
                        torch.from_numpy(Fmat).to(device),
                        torch.from_numpy(Lb).to(device),
                    ).cpu().numpy()
                # rebuild full posterior: mass on cand from softmax(logits), preserve outside via base tail
                P = base_p.copy()
                mass = base_p[np.arange(n)[:, None], cand].sum(1)
                probs = softmax(logits, axis=1) * mass[:, None]
                P[np.arange(n)[:, None], cand] = 0.5 * base_p[np.arange(n)[:, None], cand] + 0.5 * probs
                P = P / P.sum(1, keepdims=True)
                revised, _ = rescore(model_rr, P, other, q.numpy(), g.numpy())
                pred = ids[(revised @ ctx["util_t3"].T).argmax(1)]
                sc = eval_ocf_closed_bank(pred, ids, pix, ctx["memo_t3"], n_workers=6)
                m = metrics_L(revised)
                r200 = float((cand == np.arange(n)[:, None]).any(1).mean())
                return {"scores": np.asarray(sc, np.float64), **m, "r200": r200}

            rec_B.append(apply_list(F_B, cand_B, Lb_B, base))
            rec_C.append(apply_list(F_C, cand_C, Lb_C, base))

        def agg(recs):
            sc = np.concatenate([r["scores"] for r in recs])
            return {
                "ocf": float(sc.mean()),
                "scores_glyph": sc.reshape(3, n).mean(0),
                "top1": float(np.mean([r["top1"] for r in recs])),
                "r_at_100": float(np.mean([r["r_at_100"] for r in recs])),
                "r_at_200": float(np.mean([r["r200"] for r in recs])),
            }

        t3_list[mouse] = {"B": agg(rec_B), "C": agg(rec_C), "model": model, "n_feat": n_feat, "wall": wall}
        log(f"  T3 {mouse} listB={t3_list[mouse]['B']['ocf']:.4f} listC={t3_list[mouse]['C']['ocf']:.4f}")

    # ── T2 list ──
    t2_list = {}
    util2 = ctx["util_t2"]
    for mouse in ("mice1", "mice2"):
        log(f"  T2 list train {mouse}…")
        raws = ctx["raw_by_mouse"][mouse]
        lodo = np.load(CACHE / "t2_inner_lodo.npz")
        feats_l, Lb_l, y_l, soft_l = [], [], [], []
        # ST proxy for LODO already in t2_st; rebuild quickly per hold
        enc = ctx["st_models"][mouse]["enc"]
        for hold_i in range(3):
            L_dead_h = lodo[f"{mouse}_h{hold_i}"]
            src = [i for i in range(3) if i != hold_i]
            proto = np.mean([raws[i][:, :3].mean(1) for i in src], 0)
            q_raw = raws[hold_i][:, :3].mean(1)
            # ST
            xq = preprocess_trial(q_raw)
            mu = xq.mean(0, keepdims=True)
            sd = np.maximum(xq.std(0, keepdims=True), 0.12)
            xq = ((xq - mu) / sd).astype(np.float32)
            xp = ((preprocess_trial(proto) - mu) / sd).astype(np.float32)
            bq, bp = band4_from_raw(q_raw), band4_from_raw(proto)
            with torch.no_grad():
                zq = enc.encode_neural(torch.from_numpy(xq).to(device), torch.from_numpy(bq).to(device)).cpu()
                zp = enc.encode_neural(torch.from_numpy(xp).to(device), torch.from_numpy(bp).to(device)).cpu()
                L_st = (12.0 * zq @ zp.T).detach().numpy().astype(np.float32)
            L_st = L_st * (L_dead_h.std() / (L_st.std() + 1e-6))
            L_twin = twin_ll_block(
                window_counts(q_raw),
                np.mean([ctx["OOF"][mouse][i] for i in src], 0),
                ctx["rel_oof"][mouse],
            )
            L_twin = L_twin * (L_dead_h.std() / (L_twin.std() + 1e-6))
            L_base = L_dead_h
            support = softmax(L_base, axis=1).astype(np.float32) @ util2.T
            # trial sims on hold day 4 reps
            trial_sims = []
            with torch.no_grad():
                for r in range(4):
                    xr = preprocess_trial(raws[hold_i][:, r])
                    xr = ((xr - mu) / sd).astype(np.float32)
                    br = band4_from_raw(raws[hold_i][:, r])
                    zr = enc.encode_neural(torch.from_numpy(xr).to(device), torch.from_numpy(br).to(device)).cpu()
                    trial_sims.append((12.0 * zr @ zp.T).detach().numpy())
            trial_sims = np.stack(trial_sims, 0)
            Fmat, cand, Lb = build_candidate_features(
                L_base, L_st, L_twin, None, q_raw, proto, support.astype(np.float32), ink_dens, trial_sims
            )
            truth_pos = np.full(n, -1, np.int64)
            for i in range(n):
                hit = np.where(cand[i] == i)[0]
                if len(hit):
                    truth_pos[i] = hit[0]
            soft = np.zeros((n, 200), np.float32)
            for i in range(n):
                soft[i] = softmax(util2[i, cand[i]] / 8.0)
            feats_l.append(Fmat)
            Lb_l.append(Lb)
            y_l.append(truth_pos)
            soft_l.append(soft)

        n_feat = feats_l[0].shape[-1]
        model, wall, hist = train_list_reranker(feats_l, Lb_l, y_l, soft_l, n_feat, device, f"t2_{mouse}")
        torch.save({"state": model.state_dict(), "n_feat": n_feat}, CACHE / f"list_t2_{mouse}.pt")

        # Outer s4
        L_dead = ctx["L76_dead_outer"][mouse]
        L_st = ctx["t2_st"][mouse]["L_st"]
        L_st_s = L_st * (L_dead.std() / (L_st.std() + 1e-6))
        proto = np.mean([raws[i][:, :3].mean(1) for i in range(3)], 0)
        q_raw = raws[3].mean(1)
        L_twin = twin_ll_block(
            window_counts(q_raw),
            np.mean([ctx["OOF"][mouse][i] for i in range(3)], 0),
            ctx["rel_oof"][mouse],
        )
        L_twin = L_twin * (L_dead.std() / (L_twin.std() + 1e-6))
        support = softmax(L_dead, 1).astype(np.float32) @ util2.T
        # trial sims
        mu = preprocess_trial(proto).mean(0, keepdims=True)
        sd = np.maximum(preprocess_trial(proto).std(0, keepdims=True), 0.12)
        with torch.no_grad():
            zp = enc.encode_neural(
                torch.from_numpy(((preprocess_trial(proto) - mu) / sd).astype(np.float32)).to(device),
                torch.from_numpy(band4_from_raw(proto)).to(device),
            ).cpu()
            trial_sims = []
            for r in range(4):
                xr = ((preprocess_trial(raws[3][:, r]) - mu) / sd).astype(np.float32)
                zr = enc.encode_neural(
                    torch.from_numpy(xr).to(device),
                    torch.from_numpy(band4_from_raw(raws[3][:, r])).to(device),
                ).cpu()
                trial_sims.append((12.0 * zr @ zp.T).detach().numpy())
            trial_sims = np.stack(trial_sims, 0)

        F_B, cand_B, Lb_B = build_candidate_features(
            L_dead, np.zeros_like(L_dead), L_twin, None, q_raw, proto, support.astype(np.float32), ink_dens, trial_sims
        )
        F_C, cand_C, Lb_C = build_candidate_features(
            L_dead, L_st_s, L_twin, None, q_raw, proto, support.astype(np.float32), ink_dens, trial_sims
        )

        def apply_t2(Fmat, cand, Lb, L_ref):
            with torch.no_grad():
                logits = model(torch.from_numpy(Fmat).to(device), torch.from_numpy(Lb).to(device)).cpu().numpy()
            # scatter into full logit matrix
            L_full = L_ref.copy()
            # replace cand scores with list logits (scaled)
            for i in range(n):
                L_full[i, cand[i]] = logits[i]
            return decode_png(L_full, ids, pix, util2, ctx["memo_t2"])

        mB = apply_t2(F_B, cand_B, Lb_B, L_dead)
        mC = apply_t2(F_C, cand_C, Lb_C, L_dead)
        t2_list[mouse] = {"B": mB, "C": mC, "n_feat": n_feat, "wall": wall, "model": model}
        log(f"  T2 {mouse} listB={mB['ocf']:.4f} listC={mC['ocf']:.4f}")

    ctx["t3_list"] = t3_list
    ctx["t2_list"] = t2_list
    return ctx


# ═══════════════════════════════════════════════════════════════
# STEP 3 — Report
# ═══════════════════════════════════════════════════════════════
def build_report(ctx):
    a0 = ctx["a0"]
    mean_dead = ctx["mean_dead"]
    mean_base = ctx["mean_base"]

    def t3_arm(name, getter):
        m1 = getter("mice1")
        m2 = getter("mice2")
        sc = 0.5 * (m1["scores_glyph"] + m2["scores_glyph"])
        sc0 = 0.5 * (
            ctx["t3_rows"]["mice1"]["alpha0"]["scores_glyph"]
            + ctx["t3_rows"]["mice2"]["alpha0"]["scores_glyph"]
        )
        # if using artifact baseline for z, rebuild from live alpha0
        pz = paired_z(sc, sc0, seed=920)
        mean_ocf = 0.5 * (m1["ocf"] + m2["ocf"])
        return {
            "arm": name,
            "m1_ocf": m1["ocf"],
            "m2_ocf": m2["ocf"],
            "mean_ocf": mean_ocf,
            "delta_vs_exp70": mean_ocf - a0,
            "z_glyph": float(pz["z"]),
            "top1": 0.5 * (m1["top1"] + m2["top1"]),
            "R@100": 0.5 * (m1["r_at_100"] + m2["r_at_100"]),
            "union_R@200": 0.5 * (m1.get("r_at_200", m1.get("r200", 0)) + m2.get("r_at_200", m2.get("r200", 0))),
        }

    # Use artifact OCF for exp70_base row but z vs live alpha0 glyph scores
    t3_table = [
        {
            "arm": "exp70_base",
            "m1_ocf": ctx["art_m1"],
            "m2_ocf": ctx["art_m2"],
            "mean_ocf": a0,
            "delta_vs_exp70": 0.0,
            "z_glyph": 0.0,
            "top1": 0.5 * (ctx["t3_rows"]["mice1"]["alpha0"]["top1"] + ctx["t3_rows"]["mice2"]["alpha0"]["top1"]),
            "R@100": 0.5 * (ctx["t3_rows"]["mice1"]["alpha0"]["r_at_100"] + ctx["t3_rows"]["mice2"]["alpha0"]["r_at_100"]),
            "union_R@200": 0.5 * (ctx["t3_rows"]["mice1"]["alpha0"]["r_at_200"] + ctx["t3_rows"]["mice2"]["alpha0"]["r_at_200"]),
        },
        t3_arm("A_st_unitattn_only", lambda m: ctx["t3_rows"][m]["st_ens"]),
        t3_arm("B_list_transformer_reranker", lambda m: ctx["t3_list"][m]["B"]),
        t3_arm("C_full_st_plus_list_transformer", lambda m: ctx["t3_list"][m]["C"]),
    ]

    def t2_arm(name, getter, tag=TAG_TRANS):
        m1 = getter("mice1")
        m2 = getter("mice2")
        mean_ocf = 0.5 * (m1["ocf"] + m2["ocf"])
        sc = 0.5 * (m1["scores"] + m2["scores"])
        sc_dead = 0.5 * (ctx["dead_ocfs"]["mice1"]["scores"] + ctx["dead_ocfs"]["mice2"]["scores"])
        pz = paired_z(sc, sc_dead, seed=921)
        return {
            "arm": name,
            "m1_ocf": m1["ocf"],
            "m2_ocf": m2["ocf"],
            "mean_ocf": mean_ocf,
            "delta_vs_exp76": mean_ocf - mean_base,
            "delta_vs_dead": mean_ocf - mean_dead,
            "z_vs_dead": float(pz["z"]),
            "top1": 0.5 * (m1["top1"] + m2["top1"]),
            "R@100": 0.5 * (m1["r_at_100"] + m2["r_at_100"]),
            "tag": tag,
            "mouse_delta_dead": {
                "mice1": m1["ocf"] - ctx["dead_ocfs"]["mice1"]["ocf"],
                "mice2": m2["ocf"] - ctx["dead_ocfs"]["mice2"]["ocf"],
            },
        }

    t2_table = [
        t2_arm("exp76_base", lambda m: ctx["base_ocfs"][m], tag="LOCKED_BASELINE"),
        t2_arm("exp76_dead_p0.25", lambda m: ctx["dead_ocfs"][m]),
        t2_arm("A_st_unitattn_fuse", lambda m: ctx["t2_st"][m]["metrics"]),
        t2_arm("B_list_transformer_reranker", lambda m: ctx["t2_list"][m]["B"]),
        t2_arm("C_full_st_plus_list_transformer", lambda m: ctx["t2_list"][m]["C"]),
    ]

    # Gate
    t3_cands = [r for r in t3_table if r["arm"] != "exp70_base"]
    t2_cands = [r for r in t2_table if r["arm"] not in ("exp76_base", "exp76_dead_p0.25")]
    best_t3 = max(t3_cands, key=lambda r: (r["delta_vs_exp70"], r["z_glyph"]))
    best_t2 = max(t2_cands, key=lambda r: (r["delta_vs_dead"], r["z_vs_dead"]))

    def no_mouse_regress(row, key="mouse_delta_dead"):
        d = row.get(key) or {}
        return all(v >= -0.25 for v in d.values()) if d else True

    t3_launch = best_t3["delta_vs_exp70"] >= 1.0 and best_t3["z_glyph"] >= 3.0
    t2_launch = (
        best_t2["delta_vs_dead"] >= 1.0
        and best_t2["z_vs_dead"] >= 3.0
        and no_mouse_regress(best_t2)
    )
    t3_iter = 0.40 <= best_t3["delta_vs_exp70"] < 1.0 and best_t3["z_glyph"] >= 2.5
    t2_iter = 0.40 <= best_t2["delta_vs_dead"] < 1.0 and best_t2["z_vs_dead"] >= 2.5

    if t3_launch or t2_launch:
        verdict = "LAUNCH_GPU_EXP92C"
    elif t3_iter or t2_iter:
        verdict = "ITERATE_PROMISING"
    else:
        verdict = "KILL"

    n_params_st = {m: ctx["st_models"][m]["n_params"] for m in ("mice1", "mice2")}
    n_params_list = {
        "t3": {m: ctx["t3_list"][m]["n_feat"] for m in ctx["t3_list"]},
        "t3_model": {m: ctx["t3_list"][m]["model"].n_params() for m in ctx["t3_list"]},
        "t2_model": {m: ctx["t2_list"][m]["model"].n_params() for m in ctx["t2_list"]},
    }

    gate = {
        "verdict": verdict,
        "best_t3": best_t3,
        "best_t2": best_t2,
        "ALLOW_KAGGLE_SUBMIT": False,
    }
    report = {
        "experiment": "EXP92B_DECODER",
        "ALLOW_KAGGLE_SUBMIT": False,
        "parity": ctx["parity"],
        "n_params_st": n_params_st,
        "n_params_list": n_params_list,
        "st_walls": ctx["st_walls"],
        "list_walls": {
            "t3": {m: ctx["t3_list"][m]["wall"] for m in ctx["t3_list"]},
            "t2": {m: ctx["t2_list"][m]["wall"] for m in ctx["t2_list"]},
        },
        "task3": t3_table,
        "task2": t2_table,
        "gate": gate,
        "tag_note": "T2 dead_p0.25 / target-day stats = TRANSDUCTIVE",
    }
    save("REPORT_exp92b.json", report)
    return report


def print_report(report):
    p = report["parity"]
    print("\n" + "=" * 88)
    print("EXP92B — Zero-Leakage & Parity")
    print("=" * 88)
    print(
        f"exp70_a0_err={p['exp70_a0_err']:.4f}  exp76_base_err={p['exp76_base_err']:.4f}  "
        f"exp76_dead_err={p['exp76_dead_err']:.4f}"
    )
    print(f"n_params ST={report['n_params_st']}")
    print(f"n_params List T3/T2={report['n_params_list']['t3_model']}/{report['n_params_list']['t2_model']}")
    print(f"walls ST={report['st_walls']} List={report['list_walls']}")

    print("\nTask 3 Fold-0")
    print(f"{'arm':36} {'m1':>7} {'m2':>7} {'mean':>7} {'Δ70':>8} {'z':>7} {'top1':>7} {'R@100':>7} {'R@200':>7}")
    for r in report["task3"]:
        print(
            f"{r['arm']:36} {r['m1_ocf']:7.3f} {r['m2_ocf']:7.3f} {r['mean_ocf']:7.3f} "
            f"{r['delta_vs_exp70']:+8.3f} {r['z_glyph']:7.2f} {r['top1']:7.4f} {r['R@100']:7.4f} {r['union_R@200']:7.4f}"
        )

    print("\nTask 2 Fold-0 (TRANSDUCTIVE)")
    print(
        f"{'arm':36} {'m1':>7} {'m2':>7} {'mean':>7} {'Δ76':>8} {'Δdead':>8} {'z_d':>7} {'top1':>7} {'R@100':>7}"
    )
    for r in report["task2"]:
        print(
            f"{r['arm']:36} {r['m1_ocf']:7.3f} {r['m2_ocf']:7.3f} {r['mean_ocf']:7.3f} "
            f"{r['delta_vs_exp76']:+8.3f} {r['delta_vs_dead']:+8.3f} {r['z_vs_dead']:7.2f} "
            f"{r['top1']:7.4f} {r['R@100']:7.4f}"
        )

    g = report["gate"]
    print("\n" + "=" * 88)
    print(f"GPU SCALE-UP VERDICT: {g['verdict']}")
    print(
        f"  best_t3={g['best_t3']['arm']} Δ={g['best_t3']['delta_vs_exp70']:+.3f} z={g['best_t3']['z_glyph']:.2f}"
    )
    print(
        f"  best_t2={g['best_t2']['arm']} Δ_dead={g['best_t2']['delta_vs_dead']:+.3f} z={g['best_t2']['z_vs_dead']:.2f}"
    )
    print("STOP — ALLOW_KAGGLE_SUBMIT = False")
    print("=" * 88)


def main():
    t0 = time.time()
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    device = device_prefer()
    log(f"device={device}")
    ctx = step0_parity_and_cache(device)
    ctx = step1_st(ctx)
    ctx = step2_list(ctx)
    report = build_report(ctx)
    report["elapsed_sec"] = time.time() - t0
    save("REPORT_exp92b.json", report)
    print_report(report)
    log(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
