"""3-fold glyph-chunk OOF training — glyph-major batches across sessions."""
from __future__ import annotations

import time

import numpy as np
import torch

from siclink.exp84_forward_v1_twin.loss import gain_invariant_poisson_nll, rf_regularizer
from siclink.exp84_forward_v1_twin.v3_model import JointTwinV3
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def make_glyph_folds(train_ids: np.ndarray, n_folds: int = 3, seed: int = 84) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.asarray(train_ids))
    return [np.array(c, np.int64) for c in np.array_split(ids, n_folds)]


def empiric_base_rates(counts_by_sess: list[np.ndarray]) -> np.ndarray:
    """list of (G,U,W) per session → (n_sess, U, W) mean."""
    return np.stack([c.mean(0) for c in counts_by_sess], 0).astype(np.float32)


def train_oof_fold(
    model: JointTwinV3,
    *,
    g13: np.ndarray,
    mouse_data: dict,
    train_glyph_ids: np.ndarray,
    device: torch.device,
    epochs: int = 70,
    lr: float = 2e-3,
    seed: int = 84,
) -> dict:
    """Glyph-major: encode CNN once per batch, then all (mouse, session) readouts."""
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)
    history = []
    t0 = time.time()
    gids = np.asarray(train_glyph_ids, np.int64)

    # Cache tensors once (index on CPU, move batch slices)
    g13_t = torch.from_numpy(np.asarray(g13, np.float32))
    cached = {}
    for mouse, md in mouse_data.items():
        cached[mouse] = {
            "counts": [torch.from_numpy(np.asarray(c, np.float32)) for c in md["counts_sess"]],
            "rel": md["rel"].to(device),
        }

    bs = 64
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(gids))
        ep_loss, steps = 0.0, 0
        for i0 in range(0, len(order), bs):
            b_local = order[i0 : i0 + bs]
            bg = torch.from_numpy(gids[b_local])
            # MPS: never non_blocking — races produce NaN losses
            xb = g13_t[bg].to(device)
            feat = model.encode(xb)
            terms = []
            for mouse, md in cached.items():
                for si, counts_t in enumerate(md["counts"]):
                    yb = counts_t[bg].to(device)
                    sb = torch.full((len(bg),), si, dtype=torch.long, device=device)
                    pred = model.rates_from_feat(feat, mouse, sb)
                    terms.append(gain_invariant_poisson_nll(yb, pred, reliability=md["rel"]))
                terms.append(rf_regularizer(model.readouts[mouse].xy, model.readouts[mouse].log_sig_c))
            loss = torch.stack(terms).sum() / max(len(terms) - len(cached), 1)
            if not bool(torch.isfinite(loss).item()):
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            ep_loss += float(loss.detach().item())
            steps += 1
        sched.step()
        mean_loss = ep_loss / max(steps, 1)
        history.append(mean_loss)
        if ep % 5 == 0 or ep == epochs - 1:
            print(
                f"[oof] ep={ep} loss={mean_loss:.4f} lr={sched.get_last_lr()[0]:.2e} "
                f"wall={time.time()-t0:.0f}s steps={steps}",
                flush=True,
            )
    return {"history": history, "wall_s": time.time() - t0, "loss_last": history[-1] if history else None}


@torch.no_grad()
def predict_rates_bag(
    models: list[JointTwinV3],
    g13_cand: np.ndarray,
    mouse: str,
    session_idx: int,
    device: torch.device,
    bs: int = 128,
) -> np.ndarray:
    outs = []
    for m in models:
        m = m.to(device).eval()
        parts = []
        for i0 in range(0, len(g13_cand), bs):
            xb = torch.from_numpy(g13_cand[i0 : i0 + bs]).to(device)
            feat = m.encode(xb)
            sb = torch.full((len(xb),), session_idx, dtype=torch.long, device=device)
            parts.append(m.rates_from_feat(feat, mouse, sb).float().cpu().numpy())
        outs.append(np.concatenate(parts, 0))
    return np.mean(outs, 0).astype(np.float32)


def oof_reliability(
    models_by_hold: list[JointTwinV3],
    hold_ids: list[np.ndarray],
    g13: np.ndarray,
    mouse_data: dict,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Per-(mouse, unit) reliability from OOF corr."""
    rel = {}
    for mouse, md in mouse_data.items():
        U = md["counts_sess"][0].shape[1]
        pred_list, obs_list = [], []
        for fold_i, model in enumerate(models_by_hold):
            gids = hold_ids[fold_i]
            for si, counts_g in enumerate(md["counts_sess"]):
                rates = predict_rates_bag([model], g13[gids], mouse, si, device)
                pred_list.append(rates.reshape(len(gids), U, -1))
                obs_list.append(counts_g[gids])
        P = np.concatenate(pred_list, 0).mean(-1)
        O = np.concatenate(obs_list, 0).mean(-1)
        r = np.zeros(U, np.float64)
        for u in range(U):
            if P[:, u].std() < 1e-8 or O[:, u].std() < 1e-8:
                continue
            r[u] = np.corrcoef(P[:, u], O[:, u])[0, 1]
        r = np.nan_to_num(np.maximum(r, 0.0), nan=0.0) ** 0.75
        if r.mean() < 1e-8:
            r = np.ones(U)
        else:
            r = r / r.mean()
        rel[mouse] = torch.from_numpy(np.clip(r, 0.05, 10.0).astype(np.float32))
    return rel
