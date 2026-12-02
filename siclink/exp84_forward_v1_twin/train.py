"""Joint multi-mouse training loop (AdamW + cosine, optional bf16)."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from siclink.exp84_forward_v1_twin.loss import gain_invariant_poisson_nll, rf_regularizer, session_gain_reg
from siclink.exp84_forward_v1_twin.model import JointMultiMouseV1Twin
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


@dataclass
class MouseBatch:
    mouse: str
    x13: torch.Tensor  # N,13,64,64
    counts: torch.Tensor  # N,U,T
    sess: torch.Tensor  # N
    reliability: torch.Tensor  # U


def train_joint(
    model: JointMultiMouseV1Twin,
    batches: dict[str, MouseBatch],
    *,
    device: torch.device,
    epochs: int = 40,
    lr: float = 1e-3,
    seed: int = 84,
    log_every: int = 5,
) -> dict:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    history = []
    t0 = time.time()
    rng = np.random.default_rng(seed)
    skipped = 0

    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        steps = 0
        order = []
        for m in batches:
            n = len(batches[m].x13)
            idx = rng.permutation(n)
            bs = min(128 if device.type == "cuda" else 96, n)
            for i0 in range(0, n, bs):
                order.append((m, idx[i0 : i0 + bs]))
        rng.shuffle(order)
        for m, bidx in order:
            mb = batches[m]
            xb = mb.x13[bidx].to(device, non_blocking=True)
            yb = mb.counts[bidx].to(device, non_blocking=True)
            sb = mb.sess[bidx].to(device, non_blocking=True)
            rel = mb.reliability.to(device)
            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(xb, m, sb)
                    loss = gain_invariant_poisson_nll(yb.float(), pred.float(), reliability=rel)
                    loss = loss + rf_regularizer(model.readouts[m].xy, model.readouts[m].log_sigma)
                    loss = loss + session_gain_reg(model.sess_gain[m].weight)
            else:
                pred = model(xb, m, sb)
                loss = gain_invariant_poisson_nll(yb, pred, reliability=rel)
                loss = loss + rf_regularizer(model.readouts[m].xy, model.readouts[m].log_sigma)
                loss = loss + session_gain_reg(model.sess_gain[m].weight)
            if not torch.isfinite(loss):
                skipped += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            ep_loss += float(loss.detach().float().cpu())
            steps += 1
        sched.step()
        mean_loss = ep_loss / max(steps, 1)
        history.append(mean_loss)
        if ep % log_every == 0 or ep == epochs - 1:
            print(
                f"[train] ep={ep} loss={mean_loss:.4f} lr={sched.get_last_lr()[0]:.2e} skip={skipped}",
                flush=True,
            )

    return {
        "history": history,
        "wall_s": time.time() - t0,
        "bf16": use_bf16,
        "loss_first": history[0] if history else None,
        "loss_last": history[-1] if history else None,
        "decreasing": bool(history and np.isfinite(history[-1]) and history[-1] < history[0]),
        "skipped_batches": skipped,
    }


@torch.no_grad()
def predict_rates(
    model: JointMultiMouseV1Twin,
    x13: np.ndarray,
    mouse: str,
    session_idx: int,
    device: torch.device,
    bs: int = 128,
) -> np.ndarray:
    model.eval()
    outs = []
    sess = torch.full((bs,), session_idx, dtype=torch.long, device=device)
    for i0 in range(0, len(x13), bs):
        xb = torch.from_numpy(x13[i0 : i0 + bs]).to(device)
        s = sess[: len(xb)]
        outs.append(model(xb, mouse, s).float().cpu().numpy())
    return np.concatenate(outs, 0)
