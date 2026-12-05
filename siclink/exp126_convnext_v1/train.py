"""Interleaved multi-mouse training + EMA for EXP126."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.99):
        self.ema = deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for pe, p in zip(self.ema.parameters(), model.parameters()):
            pe.data.mul_(d).add_(p.data, alpha=1.0 - d)
        for be, b in zip(self.ema.buffers(), model.buffers()):
            be.data.copy_(b.data)


def gen_ce_loss(yhat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """In-batch Σ⁻¹-style contrastive: logits = yh @ yt.T (row-centered)."""
    B = yhat.shape[0]
    yh = yhat.reshape(B, -1)
    yt = y.reshape(B, -1)
    yh = yh - yh.mean(1, keepdim=True)
    yt = yt - yt.mean(1, keepdim=True)
    yh = yh / (yh.norm(dim=1, keepdim=True) + 1e-6)
    yt = yt / (yt.norm(dim=1, keepdim=True) + 1e-6)
    logits = yh @ yt.T * 10.0
    return F.cross_entropy(logits, torch.arange(B, device=yhat.device))


def mouse_loss(yhat, y, w_ch, readout) -> torch.Tensor:
    err = F.mse_loss(yhat, y, reduction="none")
    mse = (err * w_ch[None]).mean()
    return mse + 0.02 * gen_ce_loss(yhat, y) + readout.reg_M()


def prep_norm(Y: np.ndarray, fit: np.ndarray):
    mu = Y[fit].mean(0)
    sd = np.maximum(Y[fit].std(0), 1e-3)
    Yn = ((Y - mu) / sd).astype(np.float32)
    w = (sd / sd.mean()).astype(np.float32)
    return Yn, mu, sd, w


@torch.no_grad()
def predict_denorm(model, X, mu1, sd1, mu2, sd2, device, bs=64):
    model.eval()
    Xt = torch.from_numpy(X).to(device)
    o1, o2 = [], []
    for i0 in range(0, len(X), bs):
        p1, p2 = model(Xt[i0 : i0 + bs])
        o1.append(p1.cpu().numpy())
        o2.append(p2.cpu().numpy())
    Y1 = np.concatenate(o1, 0) * sd1 + mu1
    Y2 = np.concatenate(o2, 0) * sd2 + mu2
    return Y1.astype(np.float32), Y2.astype(np.float32)


def train_joint(
    model,
    X,
    Y1,
    Y2,
    fit_idx,
    val_idx,
    device,
    epochs: int,
    seed: int,
    freeze_backbone: bool,
    monitor_every: int = 2,
    fev_fn=None,
):
    """
    Interleaved loss = loss_m1 + loss_m2 every step.
    Returns best_epoch (by fev_fn on val if given else -MSE), curve, stats, ema_model.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    Y1n, mu1, sd1, w1 = prep_norm(Y1, fit_idx)
    Y2n, mu2, sd2, w2 = prep_norm(Y2, fit_idx)
    Xt = torch.from_numpy(X).to(device)
    Y1t = torch.from_numpy(Y1n).to(device)
    Y2t = torch.from_numpy(Y2n).to(device)
    w1t = torch.from_numpy(w1).to(device)
    w2t = torch.from_numpy(w2).to(device)

    lr_bb = 1.5e-4 if not freeze_backbone else 0.0
    opt = torch.optim.AdamW(model.param_groups(lr_bb=max(lr_bb, 1e-8), lr_head=3e-3, wd=0.05))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    ema = ModelEMA(model, decay=0.99)

    best_ep, best_score, best_state = 1, -1e9, None
    curve = []
    interleaved_ok = True

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(fit_idx)
        total = 0.0
        nstep = 0
        for i0 in range(0, len(order), 64):
            ix = order[i0 : i0 + 64]
            xb = Xt[ix]
            p1, p2 = model(xb)
            # BOTH mice in every step (interleaved)
            loss1 = mouse_loss(p1, Y1t[ix], w1t, model.readout_m1)
            loss2 = mouse_loss(p2, Y2t[ix], w2t, model.readout_m2)
            loss = loss1 + loss2
            assert loss1.requires_grad and loss2.requires_grad
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ema.update(model)
            total += float(loss.detach())
            nstep += 1
        sched.step()
        score = -total / max(nstep, 1)
        if fev_fn is not None and (ep % monitor_every == 0 or ep == epochs or ep == 1):
            p1, p2 = predict_denorm(ema.ema, X, mu1, sd1, mu2, sd2, device)
            score = float(fev_fn(p1, p2, val_idx))
        curve.append(dict(epoch=ep, score=score, loss=total / max(nstep, 1)))
        if score > best_score:
            best_score = score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
    if best_state is not None:
        ema.ema.load_state_dict(best_state)
        model.load_state_dict(best_state)
    stats = dict(mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2, interleaved=interleaved_ok)
    return best_ep, best_score, curve, stats, ema.ema


def refit_fixed(
    model,
    X,
    Y1,
    Y2,
    fit_idx,
    device,
    epochs: int,
    seed: int,
    freeze_backbone: bool = False,
):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    Y1n, mu1, sd1, w1 = prep_norm(Y1, fit_idx)
    Y2n, mu2, sd2, w2 = prep_norm(Y2, fit_idx)
    Xt = torch.from_numpy(X).to(device)
    Y1t = torch.from_numpy(Y1n).to(device)
    Y2t = torch.from_numpy(Y2n).to(device)
    w1t = torch.from_numpy(w1).to(device)
    w2t = torch.from_numpy(w2).to(device)
    lr_bb = 1.5e-4 if not freeze_backbone else 0.0
    opt = torch.optim.AdamW(model.param_groups(lr_bb=max(lr_bb, 1e-8), lr_head=3e-3, wd=0.05))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    ema = ModelEMA(model, 0.99)
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(fit_idx)
        for i0 in range(0, len(order), 64):
            ix = order[i0 : i0 + 64]
            p1, p2 = model(Xt[ix])
            loss = mouse_loss(p1, Y1t[ix], w1t, model.readout_m1) + mouse_loss(p2, Y2t[ix], w2t, model.readout_m2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ema.update(model)
        sched.step()
    model.load_state_dict(ema.ema.state_dict())
    return dict(mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2)
