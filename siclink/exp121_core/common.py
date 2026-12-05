"""Shared data / scoring helpers for the EXP121 sprint. Fails loudly; no proxy fallbacks."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
MASTER = ROOT / ".cache_tmp/exp121_master"
MASTER.mkdir(parents=True, exist_ok=True)
RUNS = ROOT / "runs"
MICE = ("mice1", "mice2")
SESSIONS = ("session1", "session2", "session3", "session4")
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|+{(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ───────────────────────── raw spikes (25×10 ms bins + ISI<4 ms bursts) ─────────────────────────
def _catalog():
    root = load_paths().official
    return root, json.loads((root / "catalog.json").read_text())["blocks"]


def _block_counts(path: Path, U: int):
    d = np.load(path, allow_pickle=True)
    tp = d["trial_ptr"]
    nT = len(tp) - 1
    tr = np.repeat(np.arange(nT), np.diff(tp))
    ss = d["spike_samples"].astype(np.int64)
    ui = d["unit_index"].astype(np.int64)
    assert ss.max() < 7500 and ui.max() < U
    X = np.bincount((tr * U + ui) * 25 + ss // 300, minlength=nT * U * 25).reshape(nT, U, 25)
    key = tr * U + ui
    order = np.lexsort((ss, key))
    k, s = key[order], ss[order]
    burst = np.zeros(len(s), bool)
    burst[1:] = (np.diff(k) == 0) & (np.diff(s) < 120)  # ISI < 4 ms @ 30 kHz
    B = np.bincount(k[burst], minlength=nT * U).reshape(nT, U)
    assert X.max() < 256 and B.max() < 256
    return X.astype(np.uint8), B.astype(np.uint8), d


def load_train(mouse: str, session: str):
    """→ X (2748,4,U,25) uint8, B (2748,4,U) uint8 ordered exactly like exp32 read_recording."""
    p = MASTER / f"raw_train_{mouse}_{session}.npz"
    if p.exists():
        z = np.load(p)
        return z["X"], z["B"]
    root, blocks = _catalog()
    e = next(b for b in blocks if b["split"] == "train" and (b["mouse"], b["session"]) == (mouse, session))
    X, B, d = _block_counts(root / e["path"], int(e["n_units"]))
    order = np.lexsort((np.asarray(d["sample_ids"]).astype(str), np.asarray(d["target"], np.int64)))
    y = np.asarray(d["target"], np.int64)[order].reshape(2748, 4)
    assert (y == np.arange(2748)[:, None]).all()
    X = X[order].reshape(2748, 4, -1, 25)
    B = B[order].reshape(2748, 4, -1)
    np.savez(p, X=X, B=B)
    return X, B


def load_task1(mouse: str, session: str):
    """Unlabeled test/task1 block → X (340,20,U,25), B (340,20,U). Noise-only use (no labels exist)."""
    p = MASTER / f"raw_task1_{mouse}_{session}.npz"
    if p.exists():
        z = np.load(p)
        return z["X"], z["B"]
    root, blocks = _catalog()
    e = next(b for b in blocks if b.get("task") == "task1" and (b["mouse"], b["session"]) == (mouse, session))
    X, B, d = _block_counts(root / e["path"], int(e["n_units"]))
    gp = d["group_ptr"]
    assert len(gp) == 341 and (np.diff(gp) == 20).all()
    X = X.reshape(340, 20, -1, 25)
    B = B.reshape(340, 20, -1)
    np.savez(p, X=X, B=B)
    return X, B


# ───────────────────────── folds / context ─────────────────────────
def fold_ctx(fold: int):
    from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds

    patch_validation_folds()
    f = load_fold_ids(fold)
    ids, unseen = np.asarray(f.seen), np.asarray(f.unseen)
    assert len(ids) == 2408 and len(unseen) == 340 and set(ids.tolist()).isdisjoint(unseen.tolist())
    assert f.heldout_session not in f.train_sessions
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    return dict(fold=fold, ids=ids, unseen=unseen, pix=pix, train_sessions=list(f.train_sessions),
                heldout_session=f.heldout_session)


def util_t3(fold: int) -> np.ndarray:
    from scripts.exp40_portable import corrected_utility

    u = np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
    with np.load(RUNS / "exp43_matrix_completion" / f"correction_f{fold}.npz") as z:
        return np.asarray(corrected_utility(u, dict(z)), np.float32)


def util_t2(fold: int) -> np.ndarray:
    return np.asarray(np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy"), np.float32)


def kernel_t2(fold: int) -> dict:
    z = np.load(ROOT / f".cache_tmp/exp96_native/kernel_t2_f{fold}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


_KT3 = {}


def kernel_t3(ctx) -> dict:
    f = ctx["fold"]
    if f not in _KT3:
        p = MASTER / f"kernel_t3_f{f}.npz"
        if p.exists():
            z = np.load(p, allow_pickle=True)
            _KT3[f] = {k: z[k] for k in z.files}
        else:
            from scripts.exp32_promoted import prepare_stimuli

            k, _ = prepare_stimuli(ctx["pix"][ctx["ids"]], ctx["pix"][ctx["unseen"]])
            np.savez(p, **k)
            _KT3[f] = k
    return _KT3[f]


def make_memo(name: str, seeds: list[Path]):
    """Exact (pred,gt) PNG-OCF memo, warm-started from earlier verified memo files (pair keys are global ids)."""
    from siclink.ocf_bank import ExactPairOCFMemo

    path = MASTER / f"memo_{name}.npz"
    memo = ExactPairOCFMemo(path)
    if len(memo) == 0:
        for s in seeds:
            if not Path(s).exists():
                raise FileNotFoundError(s)
            z = np.load(s, allow_pickle=False)
            for a, b, c in zip(z["i"].tolist(), z["j"].tolist(), z["v"].tolist()):
                memo._dict[(int(a), int(b))] = float(c)
        memo._dirty = True
        memo.save()
    return memo


def exact_png(pred_ids, gt_ids, pix, memo, n_workers: int = 9) -> np.ndarray:
    """REAL exact PNG OCF through the unmodified official scorer (memoised)."""
    from siclink.ocf_bank import eval_ocf_closed_bank

    sc = np.asarray(eval_ocf_closed_bank(np.asarray(pred_ids), np.asarray(gt_ids), pix, memo, n_workers=n_workers),
                    np.float64)
    assert sc.shape == (len(pred_ids),) and np.isfinite(sc).all()
    return sc


def zg(a, b, n_glyph: int = 2408, seed: int = 121) -> dict:
    """Glyph-grouped paired bootstrap z (rows are tiles of the same glyph order)."""
    from siclink.paired_gate import paired_sample_bootstrap_z

    a = np.asarray(a, np.float64).reshape(-1, n_glyph).mean(0)
    b = np.asarray(b, np.float64).reshape(-1, n_glyph).mean(0)
    r = paired_sample_bootstrap_z(a, b, seed=seed)
    return dict(delta=float(a.mean() - b.mean()), z=float(r["z"]))


def retrieval_stats(L: np.ndarray, sess_rows: int = 2408) -> dict:
    """Standalone retrieval diagnostics; truth index = row index mod 2408."""
    n = len(L)
    truth = np.arange(n) % sess_rows
    rank = (L > L[np.arange(n), truth][:, None]).sum(1)
    top1 = L.argmax(1)
    uniq = [len(np.unique(top1[i:i + sess_rows])) for i in range(0, n, sess_rows)]
    return dict(top1=float((rank == 0).mean()), r20=float((rank < 20).mean()), r100=float((rank < 100).mean()),
                mean_sess_uniq=float(np.mean(uniq)), med_row_std=float(np.median(L.std(1))))


def corr_dc(a, b) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ───────────────────────── 10·U features: 9·U aligned Anscombe+GEVP + 1·U ISI<4ms bursts ─────────────────────────
def build_x10(mouse: str, ctx: dict, fit_reps: list[int], tag: str):
    """→ list over [train s.., heldout] of (G,4,U,10) float32, unit-major. ALL label-dependent statistics
    (profile, GEVP filters, mu/sd, reliability weights) are fit STRICTLY on train sessions × fit_reps of seen ids.
    The held-out session only receives unlabeled own-day standardization (TRANSDUCTIVE, label-free)."""
    from siclink.exp112_aligned9u_twin.features import _corr_cols, build_bank_Y9

    p = MASTER / f"x10_f{ctx['fold']}_{mouse}_{tag}.npz"
    if p.exists():
        z = np.load(p)
        return [z[f"s{i}"] for i in range(4)], dict(r_tr=z["r_tr"], r_b=z["r_b"])
    sess = [*ctx["train_sessions"], ctx["heldout_session"]]
    assert ctx["heldout_session"] not in ctx["train_sessions"]
    ids = ctx["ids"]
    X, B = zip(*[(lambda a: (a[0][ids].astype(np.float32), a[1][ids].astype(np.float32)))(load_train(mouse, s)) for s in sess])
    bank = build_bank_Y9(list(X), [0, 1, 2], list(fit_reps))
    U = bank["U"]
    sw = bank["sqrt_w"].reshape(1, 1, U, 9).astype(np.float32)
    bz = [2 * np.sqrt(b + 0.375) for b in B]
    fit = np.concatenate([bz[s][:, fit_reps] for s in range(3)], 1)  # G, 3*len(fit_reps), U
    mu, sd = fit.mean((0, 1)), np.maximum(fit.std((0, 1)), 0.05)
    h = fit.shape[1] // 2
    zf = (fit - mu) / sd
    r_b = np.clip(_corr_cols(zf[:, :h].mean(1), zf[:, h:].mean(1)), 0.0, 1.0)
    swb = (np.clip(r_b, 0.01, 1.0) ** 0.375).astype(np.float32)
    out = []
    for s in range(4):
        if s < 3:
            b = (bz[s] - mu) / sd
        else:
            b = (bz[s] - bz[s].mean((0, 1))) / np.maximum(bz[s].std((0, 1)), 0.05)
        x = np.concatenate([bank["Y9_sess"][s] * sw, (b * swb)[..., None]], -1).astype(np.float32)
        cen = x[:, fit_reps].mean((0, 1)) if s < 3 else x.mean((0, 1))  # per-session centring (label-free)
        out.append(x - cen)
    np.savez(p, **{f"s{i}": out[i] for i in range(4)}, r_tr=bank["r_tr"], r_b=r_b)
    return out, dict(r_tr=bank["r_tr"], r_b=r_b)
