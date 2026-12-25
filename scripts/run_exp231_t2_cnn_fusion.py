#!/usr/bin/env python3
"""EXP231 — Task 2: EXP192 ⊕ 10-bin (21 ms) Whitened V1 CNN.

FAB-02 lesson: Shipped + w * CNN, NOT CNN alone.
Fold 4 Task 1: CNN alone −2.60 vs Shipped; Shipped + 1.5 * CNN +4.11 (z 7.2).

EXP229 failed: CNN alone with w_emp = 0, and a naive row_z 50/50 blend into T2_1
instead of med_row_std-matched add_evidence into full EXP192 + 10 × 21 ms CNN.

Protocol
  • Base logits = full EXP192 (EXP122B + EXP168 + EXP182 + 5-shift TTA).
  • Extra evidence = calibrated eigen-LL of a 10-bin (40–250 ms, 21 ms) Whitened
    V1 CNN (EXP228 stem; bins=10). Query day uses the shared readout.
  • Fusion: L = add_evidence(L_exp192, L_cnn, w)  (per-row std match ⇒ med_row_std
    of the scaled CNN term equals med_row_std of EXP192). w=0 must reproduce EXP192.
  • Nested inner-LODO weight: for each of the 4 Task 2 folds, hold the fold's
    outer session. For each of the 3 inner days v, train the CNN on the other two
    inner days only, score day v, pick one shared w on the six mouse-day cells
    (mean MBR utility; ties → smaller w). Frozen w* is read once on the outer day.
  • CNN-alone and shuffled-column CNN are diagnostics, never selected.
  • Local Mac MPS only. Zero cloud. ALLOW_KAGGLE_SUBMIT=False, NO_SUBMIT=True.
  • No Kaggle submit. Fail loudly: no proxies, dummy scores, or skipped rows.

Usage (siclink venv):
  NO_SUBMIT=True ALLOW_KAGGLE_SUBMIT=False \\
    /Users/mz/.venvs/siclink/bin/python -B scripts/run_exp231_t2_cnn_fusion.py smoke
  FOLD=0 NO_SUBMIT=True ALLOW_KAGGLE_SUBMIT=False \\
    /Users/mz/.venvs/siclink/bin/python -B scripts/run_exp231_t2_cnn_fusion.py run
  NO_SUBMIT=True ALLOW_KAGGLE_SUBMIT=False \\
    /Users/mz/.venvs/siclink/bin/python -B scripts/run_exp231_t2_cnn_fusion.py all
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

# Execute this file from a git worktree so multiprocessing workers keep a stable
# __main__ path when Untitled is checked out to another branch. Imports and
# data/runs still resolve from Untitled (untracked helpers live there).
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))
sys.path.insert(0, str(ROOT))

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["NO_SUBMIT"] = "True"
os.environ["ALLOW_KAGGLE_SUBMIT"] = "False"

import numpy as np

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False
assert os.environ["NO_SUBMIT"] == "True"

FOLD = int(os.environ.get("FOLD", "0"))
MICE = ("mice1", "mice2")
UNITS = {"mice1": 134, "mice2": 78}
N_SEEN, N_BANK, G = 2408, 2748, 2408
BINS = 10
BIN_MS = 21
BATCH, INFER_BATCH = 64, 128
PROXY_SEEDS = (23101, 23102)
FULL_SEEDS = (23111, 23112, 23113)
INNER_FULL_SEEDS = FULL_SEEDS  # same ensemble as outer; inner is only for w*
PROXY_EPOCHS, FULL_EPOCHS = 10, 12
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
GATE = dict(delta=0.30, z=2.5, mouse=-0.15, control=0.10)
EXP192_OCF = {
    0: {"mice1": 48.93182724239026, "mice2": 34.34537671273729},
    1: {"mice1": 31.04494062818562, "mice2": 37.89872293199019},
}
PYTHON = "/Users/mz/.venvs/siclink/bin/python"
BCI_PYTHON = "/Users/mz/.venvs/siclink-bci/bin/python"  # scipy 1.13; GEVP signs match the cached X10 bank
T0 = time.time()
OUT = ROOT / "runs" / "exp231_t2_cnn_fusion"
paths = load_paths()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|+{(time.time() - T0) / 60:5.1f}m|e231] {msg}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is None or isinstance(o, (str, bool, int, float)):
        return o
    return str(o)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def print_snip(fn, tag: str, lo=12, hi=80) -> None:
    src, start = inspect.getsourcelines(fn)
    path = inspect.getsourcefile(fn)
    print(f"--- {tag} {path}:{start} ({len(src)} lines) ---", flush=True)
    assert lo <= len(src) <= hi, f"{tag} must print {lo}-{hi} lines, got {len(src)}"
    for i, line in enumerate(src):
        print(f"{start + i:4d}| {line.rstrip()}", flush=True)


# ───────────────────────── 10 × 21 ms Anscombe ─────────────────────────
def extract_anscombe_10bin(block, *, strict: bool = True):
    """Count spikes in 40–250 ms as 10 × 21 ms bins, then Anscombe √(c+3/8)."""
    sr = int(block.sample_rate_hz)
    start = int(round(0.040 * sr))
    bin_samp = int(round(0.021 * sr))
    assert start == 1200 and bin_samp == 630, (start, bin_samp, sr)
    U = int(block.n_units)
    n_trials = len(block.trial_ptr) - 1
    ss = np.asarray(block.spike_samples, dtype=np.int32)
    ui = np.asarray(block.unit_index, dtype=np.int32)
    trial = np.repeat(np.arange(n_trials, dtype=np.int32), np.diff(block.trial_ptr))
    b = (ss - start) // bin_samp
    keep = (b >= 0) & (b < BINS)
    flat = (trial[keep].astype(np.int64) * U + ui[keep]) * BINS + b[keep]
    raw = np.bincount(flat, minlength=n_trials * U * BINS).reshape(n_trials, U * BINS)
    labels = np.asarray(block.sample_ids).astype(str)
    target = np.asarray(block.targets, dtype=np.int64)
    order = np.lexsort((labels, target))
    ans = np.sqrt(raw[order].astype(np.float32) + 0.375)
    if not strict:
        return ans
    np.testing.assert_array_equal(target[order], np.repeat(np.arange(N_BANK), 4))
    out = ans.reshape(N_BANK, 4, U * BINS)
    assert out.shape[-1] == U * BINS and np.isfinite(out).all()
    return out


def load_counts10(mouse: str) -> np.ndarray:
    cache = OUT / f"counts_{mouse}_10bin.npy"
    if cache.exists():
        x = np.load(cache)
        assert x.shape == (4, N_BANK, 4, UNITS[mouse] * BINS) and np.isfinite(x).all()
        return x
    from src.dataloader import load_blocks

    blocks = {b.session: b for b in load_blocks(paths.official, "train") if b.mouse == mouse}
    days = [extract_anscombe_10bin(blocks[s]) for s in ("session1", "session2", "session3", "session4")]
    x = np.stack(days, 0)
    assert x.shape == (4, N_BANK, 4, UNITS[mouse] * BINS)
    tmp = cache.with_suffix(".partial.npy")
    np.save(tmp, x)
    tmp.replace(cache)
    log(f"wrote 10-bin counts {mouse} {x.shape}")
    return x


def zscore_train_only(raw, glyph_idx, rep_idx):
    g = np.asarray(glyph_idx, dtype=np.int64)
    r = np.asarray(rep_idx, dtype=np.int64)
    train = raw[:, g][:, :, r]
    mu = train.mean((1, 2), keepdims=True)
    sd = train.std((1, 2), keepdims=True).clip(0.05)
    assert float(sd.min()) > 0
    z = ((raw - mu) / sd).astype(np.float32)
    assert np.isfinite(z).all()
    return z, mu.astype(np.float32), sd.astype(np.float32)


# ───────────────────────── fusion (owned add_evidence) ─────────────────────────
def fuse(base, other, weight):
    """L = EXP192 + w * med_row_std-matched CNN. weight=0 is a bit-identical copy."""
    from scripts.exp32_gaussian import add_evidence

    base = np.asarray(base, np.float64)
    other = np.asarray(other, np.float64)
    assert base.shape == other.shape == (G, G) and np.isfinite(base).all() and np.isfinite(other).all()
    if weight == 0:
        out = np.asarray(base, dtype=np.float32).copy()
        np.testing.assert_allclose(out, base, atol=1e-5, rtol=1e-5)
        return out
    out = add_evidence(base, other, float(weight))
    centered = other - other.mean(1, keepdims=True)
    scaled = centered * base.std(1, keepdims=True) / np.maximum(other.std(1, keepdims=True), 1e-8)
    assert abs(float(np.median(scaled.std(1))) - float(np.median(base.std(1)))) < 1e-4, (
        float(np.median(scaled.std(1))),
        float(np.median(base.std(1))),
    )
    recon = base + float(weight) * scaled
    np.testing.assert_allclose(out, recon, atol=1e-5, rtol=1e-5)
    assert np.isfinite(out).all()
    return out.astype(np.float32)


def cnn_alone(base, other):
    from scripts.exp32_gaussian import add_evidence

    return add_evidence(np.asarray(base, np.float64), np.asarray(other, np.float64), None).astype(np.float32)


# ───────────────────────── CNN (EXP228 stem, 10 bins, variable sessions) ─────────────────────────
def make_encoder(units: int, sessions: int):
    import torch
    from torch import nn
    import scripts.exp228_whitened_v1_cnn as E

    class EncoderS(E.Encoder):
        """EXP228 Whitened V1 CNN with a 10-bin time head and `sessions` readouts."""

        def __init__(self, units, bins, sessions):
            super().__init__(units, bins)
            self.sessions = int(sessions)
            self.dm = nn.Parameter(torch.zeros(self.sessions, units, 16, 16))
            self.dc = nn.Parameter(torch.zeros(self.sessions, units, 64, 3))
            self.gain = nn.Parameter(torch.ones(self.sessions, units, 1))
            self.bias = nn.Parameter(torch.zeros(self.sessions, units, bins))

        def read(self, features, shared=False):
            if shared:
                return super().read(features, shared=True)
            spatial = (self.mask + self.dm).flatten(2)
            projected = (features @ spatial.flatten(0, 1).T).transpose(1, 2)
            projected = projected.reshape(len(features), self.sessions, self.units, 64).transpose(0, 1)
            temporal = (projected.unsqueeze(-1) * (self.channel + self.dc)[:, None]).sum(-2) @ self.time
            return (temporal * self.gain[:, None] + self.bias[:, None]).flatten(2)

    net = EncoderS(units, BINS, sessions).to(E.DEVICE)
    nparam = sum(p.numel() for p in net.parameters())
    assert nparam >= 300_000, nparam
    return net, nparam


def _assert_trained(losses, name):
    """OneCycle often bounces the last epoch above the start; require a real mid-run drop."""
    assert len(losses) >= 2 and np.isfinite(losses).all(), (name, losses)
    dropped = min(losses) < losses[0] - 1e-4
    assert dropped, f"{name} never dropped: start={losses[0]:.5f} min={min(losses):.5f} last={losses[-1]:.5f}"
    if losses[-1] >= losses[0]:
        log(f"{name} OneCycle bounce last={losses[-1]:.5f} >= start={losses[0]:.5f}; min={min(losses):.5f}")


def train_one(net, images, trials, idx, epochs, seed, ckpt: Path):
    import torch
    import scripts.exp228_whitened_v1_cnn as E

    ckpt.parent.mkdir(parents=True, exist_ok=True)
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert state["epochs"] == epochs, (ckpt, state["epochs"], epochs)
        net.load_state_dict(state["model"])
        losses = list(state["losses"])
        if len(losses) == epochs:
            _assert_trained(losses, ckpt.name)
            log(f"{ckpt.name} resume complete {losses[0]:.5f}->{losses[-1]:.5f} min={min(losses):.5f}")
            return losses
        raise RuntimeError(f"{ckpt} incomplete ({len(losses)}/{epochs}); refuse to silently continue a half write")
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, epochs=epochs, steps_per_epoch=math.ceil(len(idx) / BATCH))
    w = E.tensor(E.whitener(trials[:, idx].detach().cpu().numpy() if torch.is_tensor(trials) else trials[:, idx]))
    S, _, R, D = trials.shape
    assert S == net.sessions and R in (2, 4) and D == net.units * BINS, (S, R, D, net.sessions, net.units)
    days = torch.arange(S, device=E.DEVICE)[:, None]
    idx_t = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=E.DEVICE)
    losses = []
    for epoch in range(epochs):
        tick = time.monotonic()
        net.train()
        order = idx_t[torch.randperm(len(idx_t), device=E.DEVICE)]
        running = torch.zeros((), device=E.DEVICE)
        for start in range(0, len(order), BATCH):
            glyphs = order[start:start + BATCH]
            truth = trials[days, glyphs[None], torch.randint(R, (S, len(glyphs)), device=E.DEVICE)]
            dx, dy = (int(v) for v in rng.integers(-1, 2, size=2))
            mse = ((net(E.shifted(images[glyphs], dx, dy)) - truth) @ w).square().mean()
            reg = 1e-3 * (net.mask + net.dm).abs().mean() + 3.0 * (net.dm.square().mean() + net.dc.square().mean())
            opt.zero_grad(set_to_none=True)
            (mse + reg).backward()
            opt.step()
            sched.step()
            running = running + mse.detach() * len(glyphs)
        losses.append(float(running.cpu()) / len(order))
        assert np.isfinite(losses[-1]), losses
        if epoch == 0 or epoch + 1 == epochs or (epoch + 1) % 5 == 0:
            log(f"{ckpt.name} ep {epoch + 1}/{epochs} loss={losses[-1]:.5f} dt={time.monotonic() - tick:.2f}s")
    _assert_trained(losses, ckpt.name)
    tmp = ckpt.with_suffix(".partial.pt")
    torch.save(dict(model=net.state_dict(), losses=losses, epochs=epochs, seed=seed, bins=BINS), tmp)
    tmp.replace(ckpt)
    return losses


def predict_shared(states, units, sessions, images):
    import torch
    import scripts.exp228_whitened_v1_cnn as E

    acc = None
    net, _ = make_encoder(units, sessions)
    for st in states:
        net.load_state_dict(st)
        pred = E.predict(net, images, tta=True, shared=True)
        acc = pred if acc is None else acc + pred
    del net
    torch.mps.empty_cache()
    out = acc / len(states)
    assert out.shape == (len(images), units * BINS) and np.isfinite(out).all()
    return out.astype(np.float64)


def predict_session(states, units, sessions, images):
    """Per-session readout templates — eigenpack calibration matches EXP228, not shared-only."""
    import torch
    import scripts.exp228_whitened_v1_cnn as E

    acc = None
    net, _ = make_encoder(units, sessions)
    for st in states:
        net.load_state_dict(st)
        pred = E.predict(net, images, tta=True, shared=False)
        acc = pred if acc is None else acc + pred
    del net
    torch.mps.empty_cache()
    out = acc / len(states)
    assert out.shape == (sessions, len(images), units * BINS) and np.isfinite(out).all()
    return out.astype(np.float64)


def load_states(ckpts, units, sessions, epochs):
    import torch

    states = []
    for ckpt, ep in zip(ckpts, epochs):
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert state["epochs"] == ep and len(state["losses"]) == ep, ckpt
        net, nparam = make_encoder(units, sessions)
        net.load_state_dict(state["model"])
        states.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        del net
        torch.mps.empty_cache()
    return states, nparam


def fold_dir(fold: int) -> Path:
    p = OUT / f"f{fold}"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ───────────────────────── EXP192 replay ─────────────────────────
def aligned_x10(mouse, ctx, replay):
    """X10Builder whose k=0 features match the cached bank despite scipy GEVP sign flips.

    The siclink venv (scipy 1.17) flips ~40 % of GEVP eigenvector signs vs the
    siclink-bci cache. Channel-wise sign alignment recovers the cached k=0 view
    so 5-shift TTA stays in the EXP192 feature frame. Fail if k=0 still mismatches.
    """
    xb = object.__new__(replay.base.X10Builder)
    try:
        replay.base.X10Builder.__init__(xb, mouse, ctx)
    except AssertionError:
        pass
    rebuilt = replay.base.X10Builder.x10(xb, 3, "shift", 0)
    cached = xb.X0[3]
    assert rebuilt.shape == cached.shape
    a, b = rebuilt.reshape(-1, rebuilt.shape[-1]), cached.reshape(-1, cached.shape[-1])
    corr = (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12)
    sign = np.where(corr < -0.5, -1.0, 1.0).astype(np.float32).reshape(1, 1, -1)
    orig = replay.base.X10Builder.x10.__get__(xb, replay.base.X10Builder)

    def x10(s, kind, k, _orig=orig, _sign=sign):
        return (_orig(s, kind, k) * _sign).astype(np.float32)

    xb.x10 = x10
    aligned = xb.x10(3, "shift", 0)
    np.testing.assert_allclose(aligned, cached, atol=2e-3)
    nflip = int((sign.ravel() < 0).sum())
    assert nflip == 0 or float(np.min(np.abs(corr[sign.ravel() < 0]))) > 0.99, (nflip, float(np.min(corr)))
    log(f"X10 sign-align {mouse} flipped {nflip}/{sign.size} GEVP dims (scipy vs cache)")
    return xb


def _engine_tag(z) -> str:
    if "engine" not in z.files:
        return ""
    return str(np.asarray(z["engine"]).reshape(-1)[0])


def replay_exp192(fold: int, mouse: str, target: int):
    """Average 5-shift EXP192 logits and MBR prediction for one (fold, mouse, day).

    CNN training stays on the siclink venv (scipy 1.17). EXP192 logits are rebuilt
    under siclink-bci (scipy 1.13) so GEVP signs match the cached X10 bank. A
    channel-sign patch on scipy 1.17 recovered k=0 but outer TTA missed EXP192
    by 0.087 OCF (48.845 vs 48.932). Fail if bci parity misses the lock.
    """
    import numpy as np
    import torch
    from scripts import run_t2_shift_stable_pseudo as replay
    from scripts.exp32_gaussian import add_evidence
    from siclink.exp121_core.common import exact_png, fold_ctx, kernel_t2, util_t2

    dest = fold_dir(fold) / f"exp192_{mouse}_d{target}.npz"
    if dest.exists():
        z = np.load(dest)
        if _engine_tag(z) == "siclink-bci":
            L, pred = z["L"].astype(np.float64), z["pred"].astype(np.int64)
            assert L.shape == (G, G) and pred.shape == (G,) and np.isfinite(L).all()
            return L, pred
        dest.unlink()
    if Path(sys.executable).resolve() != Path(BCI_PYTHON).resolve():
        env = os.environ.copy()
        env.update(FOLD=str(fold), EXP231_REPLAY_MOUSE=mouse, EXP231_REPLAY_TARGET=str(target),
                   NO_SUBMIT="True", ALLOW_KAGGLE_SUBMIT="False")
        log(f"EXP192 replay f{fold} {mouse} d{target} via siclink-bci")
        subprocess.check_call([BCI_PYTHON, "-B", str(Path(__file__).resolve()), "replay192"], env=env, cwd=str(ROOT))
        z = np.load(dest)
        assert _engine_tag(z) == "siclink-bci"
        L, pred = z["L"].astype(np.float64), z["pred"].astype(np.int64)
        assert L.shape == (G, G) and pred.shape == (G,)
        return L, pred
    import scipy

    assert scipy.__version__.startswith("1.13"), scipy.__version__
    assert replay.FOLD == fold, (replay.FOLD, fold)
    ctx = fold_ctx(fold)
    ids, pix = ctx["ids"], ctx["pix"]
    kernel = kernel_t2(fold)
    H = replay.base.tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    util = util_t2(fold)
    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = replay.base.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    xb = replay.base.X10Builder(mouse, ctx)
    logits, lives, ldas, anchors, native_terms, _ = replay.prepare_cell(xb, mouse, target, kernel, H, ink, util)
    assert len(lives) == len(native_terms) == 5
    final = [live + replay.base.ALPHA * add_evidence(logits, z, None) for live, z in zip(lives, native_terms)]
    L = np.mean(final, axis=0).astype(np.float64)
    pred = replay.base.e168.mbr(L.astype(np.float32), util)[1].astype(np.int64)
    np.testing.assert_array_equal(pred, replay.decode(logits, lives, native_terms, util))
    if target == 3 and fold in EXP192_OCF:
        from siclink.exp121_core.common import MASTER, make_memo

        memo = make_memo(f"exp231_t2_f{fold}", [MASTER / f"memo_t2_f{fold}_run2b.npz"])
        sc = exact_png(ids[pred], ids, pix, memo, n_workers=3)
        assert abs(float(sc.mean()) - EXP192_OCF[fold][mouse]) < 1e-3, (fold, mouse, float(sc.mean()), EXP192_OCF[fold][mouse])
        log(f"EXP192 parity f{fold} {mouse} outer OCF {float(sc.mean()):.4f}")
    tmp = dest.with_suffix(".partial.npz")
    np.savez_compressed(tmp, L=L.astype(np.float32), pred=pred, med_row_std=np.median(L.std(1)),
                        engine=np.asarray(["siclink-bci"]))
    tmp.replace(dest)
    del xb, lives, ldas, native_terms, final
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    log(f"EXP192 logits f{fold} {mouse} d{target} med_row_std={float(np.median(L.std(1))):.3f} engine=siclink-bci")
    return L, pred


# ───────────────────────── CNN evidence for one cell ─────────────────────────
def cnn_cell(fold, mouse, session_ix, query_ix, tag, seeds_full):
    """Train CNN on `session_ix` (never `query_ix`); shared-readout LL on the query day."""
    import torch
    import scripts.exp228_whitened_v1_cnn as E
    from siclink.exp95a_core.folds import load_fold_ids
    from src.dataloader import load_images

    assert query_ix not in session_ix, (query_ix, session_ix)
    dest = fold_dir(fold) / f"cnn_{mouse}_{tag}.npy"
    meta_p = fold_dir(fold) / f"cnn_{mouse}_{tag}.json"
    if dest.exists() and meta_p.exists():
        L = np.load(dest)
        assert L.shape == (G, G) and np.isfinite(L).all()
        return L
    assert str(E.DEVICE) == "mps" and torch.backends.mps.is_available()
    ids = load_fold_ids(fold)
    seen = np.asarray(ids.seen, np.int64)
    assert len(seen) == N_SEEN
    raw = load_counts10(mouse)
    U = UNITS[mouse]
    D = U * BINS
    S = len(session_ix)
    z_src = raw[list(session_ix)][:, seen]
    assert z_src.shape == (S, N_SEEN, 4, D)
    cal = np.sort(np.random.default_rng(22800).permutation(N_SEEN)[:340])
    train = np.setdiff1d(np.arange(N_SEEN), cal)
    assert len(train) == 2068 and set(train).isdisjoint(set(cal))
    z_full, _, _ = zscore_train_only(z_src, np.arange(N_SEEN), np.arange(4))
    z_proxy, _, _ = zscore_train_only(z_src, train, np.arange(2))
    q_day = raw[query_ix, seen]
    q_mu, q_sd = q_day.mean((0, 1), keepdims=True), q_day.std((0, 1), keepdims=True).clip(0.05)
    query = ((q_day - q_mu) / q_sd).astype(np.float32).mean(1)
    assert query.shape == (N_SEEN, D) and np.isfinite(query).all()
    pics = load_images(paths.official)
    assert pics.shape == (N_BANK, 64, 64) and pics.dtype == np.uint8
    images = E.tensor(pics[:, None].astype(np.float32) / 255.0)[torch.as_tensor(seen, device=E.DEVICE)]
    ckpt_dir = fold_dir(fold) / "ckpt" / mouse / tag
    proxy_ck, full_ck = [], []
    for seed in PROXY_SEEDS:
        torch.manual_seed(seed)
        net, nparam = make_encoder(U, S)
        ck = ckpt_dir / f"proxy{seed}.pt"
        train_one(net, images, E.tensor(z_proxy[:, :, :2]), train, PROXY_EPOCHS, seed, ck)
        proxy_ck.append(ck)
        del net
        torch.mps.empty_cache()
    for seed in seeds_full:
        torch.manual_seed(seed)
        net, nparam = make_encoder(U, S)
        ck = ckpt_dir / f"full{seed}.pt"
        train_one(net, images, E.tensor(z_full), np.arange(N_SEEN), FULL_EPOCHS, seed, ck)
        full_ck.append(ck)
        del net
        torch.mps.empty_cache()
    proxy_states, _ = load_states(proxy_ck, U, S, [PROXY_EPOCHS] * len(proxy_ck))
    full_states, nparam = load_states(full_ck, U, S, [FULL_EPOCHS] * len(full_ck))
    mu = predict_shared(full_states, U, S, images)
    mu_sess = predict_session(full_states, U, S, images)
    proxy_sess = np.stack([predict_session([st], U, S, images) for st in proxy_states], 0)
    assert proxy_sess.shape == (len(proxy_states), S, N_SEEN, D)
    pred = np.concatenate([pr[:, cal].reshape(-1, D) for pr in proxy_sess], 0)
    true = np.concatenate([z_proxy[:, cal, 2].reshape(-1, D) for _ in proxy_states], 0)
    n_cal = len(proxy_states) * S * len(cal)
    assert pred.shape == true.shape == (n_cal, D), (pred.shape, true.shape, n_cal, D)
    pack = E.fit_eigenpack(E.residual_cov(z_full[:, :, :3]), mu_sess.reshape(-1, D), pred, true, n=1)
    pack["n"] = 4
    pack["V"] = np.einsum("dk,de,ek->k", pack["basis"], E.residual_cov(q_day[None].astype(np.float64)), pack["basis"]).clip(0.02)
    pack = E.pick_kappa(pack, z_full[0, cal].mean(1), mu[cal], np.arange(len(cal)))
    L = E.ll_calibrated_eigen(query, mu, pack)
    err = E.row_perm_err(lambda q, m: E.ll_calibrated_eigen(q, m, pack), query[:128], mu)
    assert L.shape == (G, G) and np.isfinite(L).all()
    tmp = dest.with_suffix(".partial.npy")
    np.save(tmp, L.astype(np.float64))
    tmp.replace(dest)
    write_json(meta_p, dict(
        fold=fold, mouse=mouse, tag=tag, sessions=list(session_ix), query=int(query_ix),
        params=int(nparam), kappa=float(pack["kappa"]), row_perm_err=float(err),
        med_row_std=float(np.median(L.std(1))), top1=float((L.argmax(1) == np.arange(G)).mean() * 100),
        bins=BINS, bin_ms=BIN_MS, proxy_seeds=list(PROXY_SEEDS), full_seeds=list(seeds_full),
        query_not_in_train=True,
    ))
    log(f"CNN LL f{fold} {mouse} {tag} kappa={pack['kappa']} top1={float((L.argmax(1) == np.arange(G)).mean() * 100):.2f} params={nparam}")
    del proxy_states, full_states, images
    torch.mps.empty_cache()
    return L.astype(np.float64)


# ───────────────────────── one fold ─────────────────────────
def run_fold(fold: int) -> dict:
    import torch
    from scripts.exp32_expected_ocf import posterior
    from siclink.exp121_core.common import MASTER, exact_png, fold_ctx, make_memo, util_t2
    from siclink.paired_gate import paired_sample_bootstrap_z
    import scripts.exp228_whitened_v1_cnn as E

    assert fold == FOLD == int(os.environ["FOLD"])
    assert str(E.DEVICE) == "mps" and torch.backends.mps.is_available(), "local MPS required; zero cloud"
    ctx = fold_ctx(fold)
    ids, pix, held, train_sessions = ctx["ids"], ctx["pix"], ctx["heldout_session"], ctx["train_sessions"]
    assert held not in train_sessions and len(train_sessions) == 3
    train_ix = [int(s[-1]) - 1 for s in train_sessions]
    held_ix = int(held[-1]) - 1
    assert held_ix not in train_ix
    U2 = util_t2(fold)
    assert U2.shape == (G, G)
    memo = make_memo(f"exp231_t2_f{fold}", [MASTER / f"memo_t2_f{fold}_run2b.npz"])
    lock = json.loads((ROOT / "runs/exp122_t2_crossday" / f"REPORT_B_f{fold}.json").read_text())["inner_lock"]
    tau = float(lock["tau_star"])
    truth = np.arange(G)

    def decode(L):
        p, pred = posterior(np.asarray(L, np.float32), tau), None
        pred = (p @ U2.T).argmax(1)
        return pred.astype(np.int64)

    def fastu(L):
        pred = decode(L)
        return float(U2[pred, truth].mean()), pred

    # Inner LODO: CNN trained on the other two inner days; EXP192 replayed on val day v.
    inner_table = {a: {m: [] for m in MICE} for a in ALPHAS}
    inner_cells = {}
    for mouse in MICE:
        for v in range(3):
            src = [train_ix[d] for d in range(3) if d != v]
            q = train_ix[v]
            assert q not in src and held_ix not in src + [q]
            L192, pred192 = replay_exp192(fold, mouse, v)
            Lcnn = cnn_cell(fold, mouse, src, q, tag=f"inner_v{v}", seeds_full=INNER_FULL_SEEDS)
            u0, p0 = fastu(L192)
            np.testing.assert_array_equal(p0, pred192)
            inner_cells[f"{mouse}|v{v}"] = dict(exp192_util=u0, cnn_top1=float((Lcnn.argmax(1) == truth).mean() * 100),
                                                med_row_std_exp192=float(np.median(L192.std(1))),
                                                med_row_std_cnn=float(np.median(Lcnn.std(1))))
            for a in ALPHAS:
                Lf = fuse(L192, Lcnn, a)
                if a == 0:
                    np.testing.assert_allclose(Lf, L192, atol=1e-5)
                    np.testing.assert_array_equal(decode(Lf), pred192)
                u, _ = fastu(Lf)
                inner_table[a][mouse].append(u)
            log(f"inner f{fold} {mouse} v{v} util0={u0:.3f} cnn_top1={inner_cells[f'{mouse}|v{v}']['cnn_top1']:.2f}")

    inner_mean = {a: float(np.mean([inner_table[a][m][v] for m in MICE for v in range(3)])) for a in ALPHAS}
    star = max(ALPHAS, key=lambda a: (inner_mean[a], -a))
    inner_gain = inner_mean[star] - inner_mean[0.0]
    log(f"inner f{fold} w*={star} util {inner_mean[0.0]:.3f} -> {inner_mean[star]:.3f} ({inner_gain:+.3f})")

    # Outer: CNN trained on all three train sessions, never the held-out day.
    outer = {}
    scores = {}
    for mouse in MICE:
        L192, pred192 = replay_exp192(fold, mouse, 3)
        Lcnn = cnn_cell(fold, mouse, train_ix, held_ix, tag="outer", seeds_full=FULL_SEEDS)
        shuffle = np.random.default_rng(23100 + fold + UNITS[mouse]).permutation(G)
        arms = {
            "EXP192": fuse(L192, Lcnn, 0.0),
            "FUSED": fuse(L192, Lcnn, star),
            "CNN_ONLY": cnn_alone(L192, Lcnn),
            "CONTROL_SHUFFLED_CNN": fuse(L192, Lcnn[:, shuffle], star),
        }
        np.testing.assert_array_equal(decode(arms["EXP192"]), pred192)
        for name, L in arms.items():
            pred = decode(L)
            sc = exact_png(ids[pred], ids, pix, memo, n_workers=3)
            assert sc.shape == (G,) and np.isfinite(sc).all()
            scores.setdefault(name, {})[mouse] = sc
            outer.setdefault(name, {})[mouse] = dict(
                ocf=float(sc.mean()), top1=float((pred == truth).mean() * 100),
                unique=int(len(np.unique(pred))), med_row_std=float(np.median(L.std(1))),
            )
            log(f"outer f{fold} {mouse} {name} OCF={float(sc.mean()):.4f} top1={outer[name][mouse]['top1']:.2f}")
        if fold in EXP192_OCF:
            assert abs(outer["EXP192"][mouse]["ocf"] - EXP192_OCF[fold][mouse]) < 1e-3
    np.savez_compressed(
        fold_dir(fold) / "outer_per_sample.npz",
        **{f"{name}_{m}": np.asarray(scores[name][m], np.float64) for name in scores for m in MICE},
    )

    def pooled(name):
        return np.concatenate([scores[name][m] for m in MICE])

    base = pooled("EXP192")
    vs = {}
    for name in ("FUSED", "CNN_ONLY", "CONTROL_SHUFFLED_CNN"):
        d = {m: outer[name][m]["ocf"] - outer["EXP192"][m]["ocf"] for m in MICE}
        boot = paired_sample_bootstrap_z(pooled(name), base, seed=231 + fold)
        vs[name] = dict(per_mouse=d, pooled=float(np.mean(list(d.values()))), **boot)
    fused = vs["FUSED"]
    kill_inner = star == 0.0
    mouse_ok = min(fused["per_mouse"].values()) >= GATE["mouse"]
    ctrl_ok = vs["CONTROL_SHUFFLED_CNN"]["pooled"] <= GATE["control"]
    pass_outer = (not kill_inner) and fused["pooled"] >= GATE["delta"] and fused["z"] >= GATE["z"] and mouse_ok and ctrl_ok
    verdict = "KILL_INNER" if kill_inner else ("PASS" if pass_outer else "KILL_OUTER")
    rep = dict(
        experiment="EXP231_T2_CNN_FUSION",
        fold=fold, heldout=held, train_sessions=train_sessions, tau=tau,
        ALLOW_KAGGLE_SUBMIT=False, NO_SUBMIT=True, device="mps",
        bins=BINS, bin_ms=BIN_MS, alphas=list(ALPHAS), w_star=star,
        inner=dict(util={str(a): inner_mean[a] for a in ALPHAS}, gain=inner_gain, cells=inner_cells,
                   per_alpha_mouse={str(a): {m: inner_table[a][m] for m in MICE} for a in ALPHAS}),
        outer=outer, vs_exp192=vs, gates=GATE, verdict=verdict,
        lesson="FAB-02: Shipped + w*CNN, not CNN alone. EXP229: not T2_1 50/50 row_z, not CNN-alone.",
        fusion="add_evidence(L_exp192, L_cnn, w); med_row_std of scaled CNN matches EXP192",
    )
    write_json(fold_dir(fold) / "REPORT.json", rep)
    log(f"f{fold} verdict={verdict} w*={star} Δ={fused['pooled']:+.3f} z={fused['z']:.2f}")
    return rep


def combine() -> dict:
    from siclink.paired_gate import paired_sample_bootstrap_z

    folds = {}
    for f in range(4):
        p = fold_dir(f) / "REPORT.json"
        assert p.exists(), f"missing {p}"
        folds[f] = json.loads(p.read_text())
    sample_c, sample_b = [], []
    have_rows = True
    for f in range(4):
        zpath = fold_dir(f) / "outer_per_sample.npz"
        if not zpath.exists():
            have_rows = False
            break
        z = np.load(zpath)
        sample_c.append(np.concatenate([z[f"FUSED_{m}"] for m in MICE]))
        sample_b.append(np.concatenate([z[f"EXP192_{m}"] for m in MICE]))
    per_fold = []
    for f in range(4):
        r = folds[f]
        d = r["vs_exp192"]["FUSED"]
        per_fold.append(dict(fold=f, w_star=r["w_star"], verdict=r["verdict"],
                             delta=d["pooled"], z=d["z"], per_mouse=d["per_mouse"],
                             exp192={m: r["outer"]["EXP192"][m]["ocf"] for m in MICE},
                             fused={m: r["outer"]["FUSED"][m]["ocf"] for m in MICE},
                             cnn_only={m: r["outer"]["CNN_ONLY"][m]["ocf"] for m in MICE}))
    deltas = [x["delta"] for x in per_fold]
    pooled = dict(mean_delta=float(np.mean(deltas)), per_fold=deltas,
                  w_star={str(f): folds[f]["w_star"] for f in range(4)})
    if have_rows:
        pooled.update(paired_sample_bootstrap_z(np.concatenate(sample_c), np.concatenate(sample_b), seed=231))
    any_inner_kill = any(folds[f]["verdict"] == "KILL_INNER" for f in range(4))
    n_pass = sum(folds[f]["verdict"] == "PASS" for f in range(4))
    verdict = "PASS_4FOLD" if n_pass == 4 else ("MIXED" if n_pass else "KILL")
    if any_inner_kill and n_pass == 0:
        verdict = "KILL_INNER"
    out = dict(
        experiment="EXP231_T2_CNN_FUSION",
        ALLOW_KAGGLE_SUBMIT=False, NO_SUBMIT=True, submitted=False, device="local MPS",
        hypothesis="EXP192 + w * add_evidence(10×21ms Whitened V1 CNN) beats EXP192 on Task 2. Not CNN alone.",
        expected_impact="+0.5 to +3.0 Task 2 OCF if FAB-02 fusion transfers; kill if w*=0 or outer Δ<+0.30/z<2.5",
        lesson_fab02="Fold 4 T1: CNN alone −2.60 vs Shipped; Shipped + 1.5*CNN +4.11 (z 7.2)",
        lesson_exp229="CNN alone / w_emp=0 and 50/50 row_z into T2_1 is the rejected protocol",
        fusion="med_row_std-matched add_evidence into full EXP192",
        bins=BINS, bin_ms=BIN_MS, folds=per_fold, pooled=pooled, verdict=verdict,
        inner_w={str(f): folds[f]["w_star"] for f in range(4)},
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        wall_s=time.time() - T0,
    )
    write_json(OUT / "REPORT_exp231.json", out)
    log(f"REPORT_exp231.json verdict={verdict} mean Δ={pooled['mean_delta']:+.3f}")
    return out


def require_exp230_free() -> None:
    report = ROOT / "runs/exp230_diff_ocf_gray/REPORT_exp230.json"
    assert report.exists(), (
        f"EXP231 must wait until EXP230 frees MPS; missing {report}. "
        "Do not start GPU work while EXP230 is running."
    )


def smoke() -> None:
    from src.dataloader import load_blocks

    print_snip(extract_anscombe_10bin, "extract_anscombe_10bin", 12, 40)
    print_snip(fuse, "fuse_add_evidence", 12, 40)
    print_snip(make_encoder, "EncoderS", 12, 50)
    ds_blocks = [b for b in load_blocks(paths.demo, "train") if b.mouse == "mice1"]
    assert ds_blocks, "demo mice1 missing"
    y = extract_anscombe_10bin(ds_blocks[0], strict=False)
    assert y.ndim == 2 and y.shape[1] % BINS == 0 and np.isfinite(y).all()
    base = np.random.default_rng(0).normal(size=(G, G)).astype(np.float64)
    other = np.random.default_rng(1).normal(size=(G, G)).astype(np.float64)
    z0 = fuse(base, other, 0.0)
    np.testing.assert_allclose(z0, base.astype(np.float32), atol=0, rtol=0)
    z1 = fuse(base, other, 1.5)
    assert z1.shape == (G, G) and np.isfinite(z1).all()
    assert not np.allclose(z1, z0)
    import torch
    from torch import nn  # noqa: F401

    if torch.backends.mps.is_available():
        net, nparam = make_encoder(UNITS["mice1"], 3)
        assert nparam >= 300_000
        log(f"smoke EncoderS mice1/3sess params={nparam}")
        del net
        torch.mps.empty_cache()
    write_json(OUT / "SMOKE.json", dict(ok=True, bins=BINS, bin_ms=BIN_MS, demo_rows=int(y.shape[0])))
    log("smoke ok")


def run_all() -> None:
    env_base = os.environ.copy()
    env_base.update(NO_SUBMIT="True", ALLOW_KAGGLE_SUBMIT="False", COPYFILE_DISABLE="1",
                    PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", PYTORCH_ENABLE_MPS_FALLBACK="1")
    for f in range(4):
        done = fold_dir(f) / "REPORT.json"
        if done.exists():
            log(f"fold {f} already has REPORT.json")
            continue
        env = dict(env_base)
        env["FOLD"] = str(f)
        log(f"launch fold {f}")
        subprocess.check_call([PYTHON, "-B", str(Path(__file__).resolve()), "run"], env=env, cwd=str(ROOT))
        assert done.exists()
    combine()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ("run" if "FOLD" in os.environ else "all")
    if cmd == "smoke":
        smoke()
    elif cmd == "run":
        require_exp230_free()
        os.environ["FOLD"] = str(FOLD)
        run_fold(FOLD)
    elif cmd == "all":
        require_exp230_free()
        run_all()
    elif cmd == "combine":
        combine()
    elif cmd == "replay192":
        mouse = os.environ["EXP231_REPLAY_MOUSE"]
        target = int(os.environ["EXP231_REPLAY_TARGET"])
        os.environ["FOLD"] = str(FOLD)
        replay_exp192(FOLD, mouse, target)
    else:
        raise SystemExit(f"unknown command {cmd}")
