"""ST-TwinV5-V2 training: interleaved joint multi-mouse + session-delta dropout."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast

from siclink.exp99_gm.st_twin_v5 import STTwinV5, poisson_nll, corr_loss


def train_interleaved(
    model: STTwinV5,
    x5: np.ndarray,
    rates: dict,
    train_sessions: list[int],
    device,
    seed: int,
    epochs: int = 18,
    p_drop_delta: float = 0.30,
    wd_delta: float = 2e-2,
    wd_base: float = 1e-4,
    batch: int = 96,
):
    """Each step: loss_m1 + loss_m2 on matched glyph batch; Δ dropout trains Base."""
    assert len(train_sessions) >= 3
    assert len(set(train_sessions)) == len(train_sessions)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    base_params, delta_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (delta_params if ".dxy" in n or ".dW" in n or ".db" in n else base_params).append(p)
    opt = torch.optim.AdamW(
        [{"params": base_params, "weight_decay": wd_base}, {"params": delta_params, "weight_decay": wd_delta}],
        lr=1.5e-3,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = GradScaler()
    G = len(x5)
    losses = []
    model.train()
    for ep in range(epochs):
        ix = rng.permutation(G)
        total, nstep = 0.0, 0
        for i in range(0, G, batch):
            b = ix[i : i + batch]
            xb = torch.from_numpy(x5[b]).to(device)
            if rng.random() < 0.7:
                sh = int(round(float(rng.uniform(-1.5, 1.5))))
                sw = int(round(float(rng.uniform(-1.5, 1.5))))
                xb = torch.roll(xb, shifts=(sh, sw), dims=(-2, -1))
            if rng.random() < 0.25:
                xb = F.max_pool2d(xb, 3, stride=1, padding=1) if rng.random() < 0.5 else -F.max_pool2d(-xb, 3, stride=1, padding=1)
            drop_delta = rng.random() < p_drop_delta
            use_delta = not drop_delta
            s = int(rng.choice(train_sessions))
            sb = torch.full((len(b),), s, device=device, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            with autocast(dtype=torch.bfloat16):
                loss = xb.new_zeros(())
                for mouse in ("mice1", "mice2"):
                    # rates[mouse] is dict session_idx -> (G,U,8)
                    yb = torch.from_numpy(rates[mouse][s][b]).to(device)
                    pred = model(xb, mouse, sb, use_delta=use_delta)
                    loss = loss + poisson_nll(pred.float(), yb) + 0.35 * corr_loss(pred.float(), yb)
                loss = loss + 0.05 * model.delta_reg()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach())
            nstep += 1
        sched.step()
        losses.append(total / max(nstep, 1))
    assert losses[-1] < losses[0] or losses[-1] < 2.5, f"loss did not decrease: {losses[0]:.3f}->{losses[-1]:.3f}"
    return losses


def build_rates(session_raw: dict[int, np.ndarray], use_n_reps=4):
    """session_raw: {session_idx: (G,4,U,25)} → {session_idx: (G,U,8)}.
    use_n_reps: 4 for T2, 3 for T3 (hold rep3).
    """
    from siclink.exp99_gm.score import anscombe_windows

    out = {}
    for s, raw in session_raw.items():
        X = anscombe_windows(raw[:, :use_n_reps])
        out[int(s)] = X.mean(1)
    return out


@torch.no_grad()
def predict_templates(model, x5, mouse, session, device, use_delta=True, batch=256):
    model.eval()
    outs = []
    for i in range(0, len(x5), batch):
        xb = torch.from_numpy(x5[i : i + batch]).to(device)
        sb = torch.full((len(xb),), session, device=device, dtype=torch.long)
        outs.append(model(xb, mouse, sb, use_delta=use_delta).float().cpu().numpy())
    return np.concatenate(outs, 0)


def ens_predict(models, x5, mouse, session, device, use_delta=True, mean_delta_sessions=None):
    """If mean_delta_sessions given and use_delta, average Base+Δ over those sessions' Δ."""
    if mean_delta_sessions is None or not use_delta:
        preds = [predict_templates(m, x5, mouse, session, device, use_delta=use_delta) for m in models]
        return np.mean(preds, 0)
    # Base + mean_s Δ: run use_delta=True for each s in mean_delta_sessions and average
    acc = []
    for m in models:
        ps = [predict_templates(m, x5, mouse, s, device, use_delta=True) for s in mean_delta_sessions]
        acc.append(np.mean(ps, 0))
    return np.mean(acc, 0)
