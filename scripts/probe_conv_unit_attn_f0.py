#!/usr/bin/env python3
"""Fold-0 Tower E: Dynamic Multi-Trial Conv1D + Cross-Unit Attn + exp03 fuse.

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
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.autoresearch.closed_set_cv import (  # noqa: E402
    CACHE,
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, train_residual_adapter  # noqa: E402
from siclink.exp08.session_rg import rank_gauss_apply, rank_gauss_block_own, rank_gauss_fit  # noqa: E402
from siclink.features import load_pictures  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.st_features import block_trial_cubes_5ms  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "conv_unit_attn_f0"
OUT.mkdir(parents=True, exist_ok=True)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
TAU, BETA, TOP_M = 0.75, 0.25, 32
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
N_REP = 9
T_BINS = 50
EPOCHS_TOWER = 40
EPOCHS_EXP03 = 6
BS = 64
SEED = 0
N_WORKERS = 1
K_CHOICES = (1, 4, 9)
K_PROBS = (0.4, 0.3, 0.3)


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


def top20_recall(Zi, classes, yt) -> float:
    classes = np.asarray(classes, np.int64)
    c2i = {int(c): i for i, c in enumerate(classes)}
    kk = min(20, Zi.shape[1])
    top = np.argpartition(-Zi, kk - 1, axis=1)[:, :kk]
    hit = sum(
        1
        for i, y in enumerate(yt)
        if (yi := c2i.get(int(y))) is not None and yi in set(top[i].tolist())
    )
    return hit / max(len(yt), 1)


def score_mbr(logits, classes, yt, S, bin_pics, memo):
    Zi = prepare_Zi(logits)
    pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=N_WORKERS)
    return ocf, float(ocf.mean()), float(top20_recall(Zi, classes, yt))


# --------------------- Tower E ---------------------


class TemporalMultiScaleConv(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(1, d // 3, k, padding=k // 2),
                    nn.GELU(),
                    nn.Conv1d(d // 3, d // 3, 1),
                )
                for k in (3, 7, 15)
            ]
        )
        self.fuse = nn.Conv1d(d // 3 * 3, d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B*U, 1, T)
        parts = [b(x) for b in self.branches]
        # align length (odd kernels keep T)
        t = min(p.shape[-1] for p in parts)
        parts = [p[..., :t] for p in parts]
        return self.fuse(torch.cat(parts, dim=1))


class TowerE(nn.Module):
    """Conv1D multi-scale + temporal attn pool + 2-layer unit self-attn + logK FiLM → 512-D."""

    def __init__(
        self,
        n_units: int,
        t_bins: int = 50,
        d_unit: int = 192,
        d_emb: int = 384,  # match frozen oriented-contour emb dim
        n_heads: int = 6,
        n_layers: int = 2,
    ):
        super().__init__()
        self.n_units = n_units
        self.t_bins = t_bins
        self.d_unit = d_unit
        self.d_emb = d_emb
        # d_unit must be divisible by 3 for multi-scale branches
        assert d_unit % 3 == 0 and d_unit % n_heads == 0
        self.temp = TemporalMultiScaleConv(d_unit)
        self.temp_q = nn.Linear(d_unit, 1)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_unit,
            nhead=n_heads,
            dim_feedforward=d_unit * 4,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.unit_tr = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.film = nn.Linear(1, d_unit * 2)
        self.pool = nn.Sequential(
            nn.Linear(d_unit, d_unit * 2),
            nn.GELU(),
            nn.Linear(d_unit * 2, d_unit),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(d_unit, d_emb),
            nn.GELU(),
            nn.Linear(d_emb, d_emb),
        )
        self.cls = nn.Parameter(torch.randn(1, 1, d_unit) * 0.02)

    def forward(self, x: torch.Tensor, log_k: torch.Tensor) -> torch.Tensor:
        # x: (B, U, T)
        B, U, T = x.shape
        h = self.temp(x.reshape(B * U, 1, T))  # (B*U, d, T')
        h = h.transpose(1, 2)  # (B*U, T', d)
        w = torch.softmax(self.temp_q(h).squeeze(-1), dim=-1)
        u = (h * w.unsqueeze(-1)).sum(1)  # (B*U, d)
        u = u.view(B, U, -1)
        gamma_beta = self.film(log_k)  # (B, 2d)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        u = u * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        tok = torch.cat([self.cls.expand(B, -1, -1), u], dim=1)
        tok = self.unit_tr(tok)
        emb = self.pool(tok[:, 0])
        z = self.proj(emb)
        return F.normalize(z, dim=-1)


def cosine_margin_ce(
    z: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
    *,
    scale: float = 20.0,
    margin: float = 0.15,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """z,w L2-normalized; CosFace-style margin on target logit."""
    cos = z @ w.T
    one_hot = F.one_hot(y, num_classes=w.shape[0]).float()
    logits = scale * (cos - margin * one_hot)
    return F.cross_entropy(logits, y, label_smoothing=label_smoothing)


def build_train_stack(proto, mouse: str) -> dict:
    """Anscombe 5ms + per-(mouse,session) RankGauss → (2408, 9, U, 50)."""
    t0 = time.perf_counter()
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    by_g: dict[int, list] = {}
    for it in fit:
        g = int(it["target"])
        for m in it["members"]:
            by_g.setdefault(g, []).append(m)

    classes = np.array(sorted(by_g.keys()), np.int64)
    assert len(classes) == 2408, (mouse, len(classes))

    # raw Anscombe cubes per block
    cubes_raw = {}
    for key, block in proto["blocks"].items():
        if not key.startswith(mouse + "/"):
            continue
        cubes_raw[key] = block_trial_cubes_5ms(block)  # (S,U,50)
        log(f"  cube {key} {cubes_raw[key].shape}")

    U = next(iter(cubes_raw.values())).shape[1]
    # Fit RankGauss on train_fit rows only, then transform WHOLE session cube once
    train_idx: dict[str, list[int]] = {}
    for mems in by_g.values():
        for m in mems:
            train_idx.setdefault(m.block_key, []).append(int(m.sample_index))

    rg_fit = {}
    cubes = {}  # RankGauss-transformed cubes (same keys)
    for key, cube in cubes_raw.items():
        flat = cube.reshape(len(cube), -1).astype(np.float32)
        idxs = sorted(set(train_idx.get(key, [])))
        if idxs:
            rg_fit[key] = rank_gauss_fit(flat[np.asarray(idxs)])
            cubes[key] = rank_gauss_apply(flat, rg_fit[key]).reshape(len(cube), U, T_BINS)
        else:
            # held-out session: keep raw; Val path uses block-own RG
            cubes[key] = cube
        log(f"  rg {key} fit_n={len(idxs)} done")

    stack = np.zeros((len(classes), N_REP, U, T_BINS), np.float32)
    g2i = {int(g): i for i, g in enumerate(classes)}
    for g, mems in by_g.items():
        gi = g2i[g]
        reps = [cubes[m.block_key][m.sample_index] for m in mems[:N_REP]]
        while len(reps) < N_REP:
            reps.append(reps[len(reps) % max(len(reps), 1)])
        stack[gi] = np.stack(reps[:N_REP], 0)
    log(f"  stack built in {time.perf_counter()-t0:.1f}s")

    return {
        "stack": stack,
        "classes": classes,
        "U": U,
        "cubes": cubes,
        "cubes_raw": cubes_raw,
        "rg_fit": rg_fit,
        "g2i": g2i,
    }


def pool_val_cube(
    item,
    cubes,
    cubes_raw,
    rg_fit,
    U: int,
) -> tuple[np.ndarray, float]:
    """Average available members (S2 own-RG for held-out session); return (U,T), logK."""
    mems = item["members"]
    rows = []
    for m in mems:
        if m.block_key in rg_fit and m.block_key in cubes:
            rows.append(cubes[m.block_key][m.sample_index])
        else:
            # cross-day Val-S2: block-own RankGauss on that session once, cache on cubes
            raw = cubes_raw[m.block_key]
            if m.block_key not in cubes:
                flat = raw.reshape(len(raw), -1)
                cubes[m.block_key] = rank_gauss_block_own(flat).reshape(len(raw), U, T_BINS)
            rows.append(cubes[m.block_key][m.sample_index])
    x = np.mean(np.stack(rows, 0), 0).astype(np.float32)
    k = float(len(mems))
    return x, float(np.log(max(k, 1.0)))


def train_tower(
    stack: np.ndarray,
    classes: np.ndarray,
    targets_emb: np.ndarray,
    *,
    device: torch.device,
    epochs: int,
    seed: int,
) -> tuple[TowerE, torch.Tensor, int, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    C, R, U, T = stack.shape
    assert R == N_REP and T == T_BINS
    model = TowerE(n_units=U, t_bins=T).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params >= 300_000, n_params
    # class weight matrix from contour emb
    w = F.normalize(torch.from_numpy(targets_emb[classes].astype(np.float32)).to(device), dim=-1)
    w = nn.Parameter(w.clone())  # learnable class centers init from contour
    temb = F.normalize(torch.from_numpy(targets_emb[classes].astype(np.float32)).to(device), dim=-1)
    opt = torch.optim.AdamW(
        list(model.parameters()) + [w], lr=2e-3, weight_decay=2e-2
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    stack_t = torch.from_numpy(stack).to(device)  # (C,9,U,T) stay on device
    y_all = torch.arange(C, device=device)
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(C, device=device)
        total = 0.0
        nstep = 0
        for i0 in range(0, C, BS):
            idx = perm[i0 : i0 + BS]
            if len(idx) < 8:
                continue
            B = len(idx)
            # sample K per-batch (shared K for speed) then per-glyph random subset
            K = int(np.random.choice(K_CHOICES, p=K_PROBS))
            # random K repeats: gather
            # stack_t[idx] -> (B,9,U,T); pick K of 9
            pick = torch.randperm(R, device=device)[:K]
            x = stack_t[idx][:, pick].mean(1)  # (B,U,T)
            log_k = torch.full((B, 1), float(np.log(K)), device=device, dtype=torch.float32)
            z = model(x, log_k)
            yb = y_all[idx]
            loss_ce = cosine_margin_ce(z, F.normalize(w, dim=-1), yb)
            cos_true = 1.0 - (z * temb[yb]).sum(-1).mean()
            loss = loss_ce + 0.25 * cos_true
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
            nstep += 1
        sched.step()
        if (ep + 1) % 10 == 0 or ep == 0:
            log(f"    ep{ep+1}/{epochs} loss={total/max(nstep,1):.4f}")
    model.eval()
    # freeze class weights for decode
    w_n = F.normalize(w.detach(), dim=-1)
    return model, w_n, n_params, time.perf_counter() - t0


@torch.no_grad()
def tower_logits(model: TowerE, w: torch.Tensor, X: np.ndarray, log_k: np.ndarray, device) -> np.ndarray:
    """X (N,U,T), log_k (N,) → logits (N,C) = scale * cos."""
    model.eval()
    outs = []
    scale = 20.0
    for i0 in range(0, len(X), 256):
        xb = torch.from_numpy(X[i0 : i0 + 256]).to(device)
        lk = torch.from_numpy(log_k[i0 : i0 + 256, None].astype(np.float32)).to(device)
        z = model(xb, lk)
        outs.append((scale * (z @ w.T)).cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def main() -> int:
    t_all = time.perf_counter()
    (OUT / "run.log").write_text("")
    log("TowerE Fold-0 probe start ALLOW_KAGGLE_SUBMIT=False")
    device = pick_device()
    log(f"device={device}")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0, seed=0)

    slots = {}
    train_meta = {}

    for mouse in ("mice1", "mice2"):
        log(f"=== {mouse} build stack + train ===")
        pack = build_train_stack(proto, mouse)
        stack, classes, U = pack["stack"], pack["classes"], pack["U"]
        log(f"  stack={stack.shape} U={U} glyphs={len(classes)}")
        assert stack.shape == (2408, 9, U, 50), stack.shape

        model_e, w_e, nparam, tr_s = train_tower(
            stack, classes, targets, device=device, epochs=EPOCHS_TOWER, seed=SEED
        )
        log(f"  TowerE nparam={nparam} train={tr_s:.1f}s")
        assert 300_000 <= nparam, nparam

        # exp03 base on same fold (whitened flat features — identical prior protocol)
        log(f"  train exp03 base…")
        rg = {}
        for key, block in proto["blocks"].items():
            if key.startswith(mouse + "/"):
                rg[key] = rank_gauss_block(load_raw(key, block))
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        Xrg, y, _ = explode(rg, fit)
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        Zw = embed_whitened(st, Xrg)
        model_b, classes_b, p_b = train_residual_adapter(
            Zw, y, targets, device=device, epochs=EPOCHS_EXP03, seed=SEED
        )
        assert np.array_equal(classes, classes_b)
        train_meta[mouse] = {"n_params": int(nparam), "train_s": float(tr_s), "U": int(U)}

        val_map = {"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}
        rng = np.random.default_rng(SEED)
        for task in ("S1", "S2", "S3"):
            items = [it for it in proto[val_map[task]] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[task], (mouse, task, len(items))
            # Tower features
            Xs, lks = [], []
            for it in items:
                x, lk = pool_val_cube(
                    it, pack["cubes"], pack["cubes_raw"], pack["rg_fit"], U
                )
                Xs.append(x)
                lks.append(lk)
            X_t = np.stack(Xs, 0)
            log_k = np.asarray(lks, np.float32)
            L_solo = tower_logits(model_e, w_e, X_t, log_k, device)

            # exp03 features
            Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Zq = embed_whitened(st, Xr)
            L_exp = adapter_logits(model_b, Zq, p_b, device)

            ocf_b, mean_b, t20_b = score_mbr(L_exp, classes, yt, S, bin_pics, memo)
            ocf_s, mean_s, t20_s = score_mbr(L_solo, classes, yt, S, bin_pics, memo)
            L_f = 0.5 * row_zscore(L_exp) + 0.5 * row_zscore(L_solo)
            ocf_f, mean_f, t20_f = score_mbr(L_f, classes, yt, S, bin_pics, memo)
            boot = paired_sample_bootstrap_z(ocf_f, ocf_b, n_boot=2000, seed=0)
            key = f"{task}/{mouse}"
            slots[key] = {
                "exp03_ocf": mean_b,
                "solo_ocf": mean_s,
                "fuse_ocf": mean_f,
                "fuse_delta": float(mean_f - mean_b),
                "fuse_paired_z": boot["z"],
                "exp03_top20": t20_b,
                "fuse_top20": t20_f,
                "solo_top20": t20_s,
                "n": int(len(yt)),
            }
            s = slots[key]
            log(
                f"  {key} exp03={s['exp03_ocf']:.3f} solo={s['solo_ocf']:.3f} "
                f"fuse={s['fuse_ocf']:.3f} Δ={s['fuse_delta']:+.3f} z={s['fuse_paired_z']:.2f} "
                f"top20 {s['exp03_top20']:.3f}→{s['fuse_top20']:.3f}"
            )
        memo.save()

    task_d = {
        t: 0.5 * (slots[f"{t}/mice1"]["fuse_delta"] + slots[f"{t}/mice2"]["fuse_delta"])
        for t in ("S1", "S2", "S3")
    }
    em_delta = float(np.mean(list(task_d.values())))
    em_exp = float(
        np.mean(
            [
                0.5 * (slots[f"{t}/mice1"]["exp03_ocf"] + slots[f"{t}/mice2"]["exp03_ocf"])
                for t in ("S1", "S2", "S3")
            ]
        )
    )
    em_solo = float(
        np.mean(
            [
                0.5 * (slots[f"{t}/mice1"]["solo_ocf"] + slots[f"{t}/mice2"]["solo_ocf"])
                for t in ("S1", "S2", "S3")
            ]
        )
    )
    em_fuse = float(
        np.mean(
            [
                0.5 * (slots[f"{t}/mice1"]["fuse_ocf"] + slots[f"{t}/mice2"]["fuse_ocf"])
                for t in ("S1", "S2", "S3")
            ]
        )
    )
    # overall fuse paired z: concat all 6 slots' sample deltas? Use EM bootstrap of task means
    # Approximate: mean of slot z weighted equally is weak; bootstrap equal-mean of 3 task deltas
    # For gate: require EMΔ and a conservative min slot z aggregate —
    # compute concat paired z across all mice/tasks for fuse vs exp03
    # We didn't keep ocf vectors — recompute z as mean of slot z is NOT valid.
    # Use sample-size weighted mean of deltas / pooled se from slot boots:
    # Simpler gate per user: EM Δ + require overall_paired_z — use N-weighted combine of slot z via
    # Stouffer: sum(z_i * sqrt(n_i)) / sqrt(sum(n_i))
    ns = np.array([slots[f"{t}/{m}"]["n"] for t in ("S1", "S2", "S3") for m in ("mice1", "mice2")], float)
    zs = np.array(
        [slots[f"{t}/{m}"]["fuse_paired_z"] for t in ("S1", "S2", "S3") for m in ("mice1", "mice2")],
        float,
    )
    z_stouffer = float(np.sum(zs * np.sqrt(ns)) / np.sqrt(np.sum(ns)))
    no_crash = all(slots[f"{t}/{m}"]["fuse_delta"] >= -0.20 for t in ("S1", "S2", "S3") for m in ("mice1", "mice2"))
    go = bool(em_delta >= 0.35 and z_stouffer >= 3.0 and no_crash)
    verdict = "GO_FOLD1" if go else "KILL"

    slots["Fold-0 EM"] = {
        "exp03_ocf": em_exp,
        "solo_ocf": em_solo,
        "fuse_ocf": em_fuse,
        "fuse_delta": em_delta,
        "fuse_paired_z": z_stouffer,
        "exp03_top20": None,
        "fuse_top20": None,
        "task_delta": task_d,
    }

    out = {
        "train_meta": train_meta,
        "slots": slots,
        "verdict": verdict,
        "em_delta": em_delta,
        "z_stouffer": z_stouffer,
        "no_slot_below_m0_20": no_crash,
        "elapsed_s": time.perf_counter() - t_all,
        "allow_kaggle_submit": False,
    }
    (OUT / "fold0_probe.json").write_text(json.dumps(out, indent=2, default=float))
    log(f"VERDICT={verdict} EMΔ={em_delta:+.4f} z={z_stouffer:.2f}")

    print("\ntrain:", {m: (train_meta[m]["train_s"], train_meta[m]["n_params"]) for m in train_meta})
    print("slot | exp03_ocf | solo_ocf | fuse_ocf | fuse_delta | fuse_paired_z | exp03_top20 | fuse_top20")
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
        label = key.replace("mice1", "m1").replace("mice2", "m2")
        t20b = "—" if s.get("exp03_top20") is None else f"{s['exp03_top20']:.3f}"
        t20f = "—" if s.get("fuse_top20") is None else f"{s['fuse_top20']:.3f}"
        print(
            f"{label:10s} | {s['exp03_ocf']:8.3f} | {s['solo_ocf']:8.3f} | {s['fuse_ocf']:8.3f} | "
            f"{s['fuse_delta']:+8.3f} | {s['fuse_paired_z']:8.2f} | {t20b:>10s} | {t20f:>10s}"
        )
    print(f"GATE={verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
