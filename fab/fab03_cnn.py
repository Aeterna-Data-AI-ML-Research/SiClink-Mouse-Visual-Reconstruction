"""FAB-03: evidence of the refitted n=2,748 CNN ensemble for any 64x64 grayscale candidate bank
on the public Task 1 queries (20 trials each)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B
from fab import fab03_refit as F
from fab.fab03_shipped import MICE, SLICES, sample_ids

_mem: dict = {}


def test_trials(m):
    """(4 sessions, 340 queries, 20 trials, D) Anscombe 5x42 ms features, z-scored with training statistics."""
    if ("z", m) not in _mem:
        import scripts.exp228_whitened_v1_cnn as E
        sys.path.insert(0, "sources/participant_package_en")
        from src.dataloader import load_blocks
        _, _, mu, sd = F.zscored(m)
        blocks = {b.session: b for b in load_blocks(Path("data/official_dataset"), "test", "task1") if b.mouse == m}
        ids, days = sample_ids()[4 * MICE.index(m):][:4], []
        for d in range(4):
            b = blocks[f"session{d + 1}"]
            sr, U = int(b.sample_rate_hz), int(b.n_units)
            start, width = int(round(0.040 * sr)), int(round(0.042 * sr))
            assert (start, width, U) == (1200, 1260, E.UNITS[m])
            n_trials = len(b.trial_ptr) - 1
            trial = np.repeat(np.arange(n_trials, dtype=np.int64), np.diff(b.trial_ptr))
            k = (np.asarray(b.spike_samples, np.int64) - start) // width
            keep = (k >= 0) & (k < E.BINS)
            flat = (trial[keep] * U + np.asarray(b.unit_index, np.int64)[keep]) * E.BINS + k[keep]
            raw = np.bincount(flat, minlength=n_trials * U * E.BINS).reshape(n_trials, U * E.BINS)
            assert np.array_equal(np.diff(b.group_ptr), np.full(340, 20)) and b.group_ptr[0] == 0
            assert np.array_equal(np.asarray(b.sample_ids).astype(str), ids[d])        # same row order as the shipped path
            days.append(np.sqrt(raw.astype(np.float32) + 0.375).reshape(340, 20, U * E.BINS))
        z = ((np.stack(days) - mu) / sd).astype(np.float32)
        assert z.shape == (4, 340, 20, E.UNITS[m] * E.BINS) and np.isfinite(z).all()
        _mem["z", m] = z
    return _mem["z", m]


class Ensemble:
    """Ten full encoders (trained on all 2,748 glyphs) with the calibrated eigenbasis likelihood."""

    def __init__(self, m):
        import torch
        import scripts.exp228_whitened_v1_cnn as E
        self.m, self.E, self.D = m, E, E.UNITS[m] * E.BINS

        def load(tag, epochs):
            state = torch.load(F.CKPT / f"{m}-{tag}.pt", map_location="cpu", weights_only=True)
            assert len(state["losses"]) == epochs and state["losses"][-1] < state["losses"][0]
            net = B.encoder(m)
            net.load_state_dict(state["model"])
            return net
        self.nets = [load(f"full{s}", E.FULL_EPOCHS) for s in F.FULL_SEEDS]
        assert len(self.nets) == 10
        z_full, z_proxy, _, _ = F.zscored(m)
        _, cal = F.split()
        img = F.images()
        P = np.stack([E.predict(load(f"proxy{s}", E.PROXY_EPOCHS), img[torch.as_tensor(cal, device=E.DEVICE)], tta=True, shared=False)
                      for s in F.PROXY_SEEDS])                      # proxy encoders never saw the 340 calibration glyphs
        mu_full = np.mean([E.predict(n, img, tta=True, shared=False) for n in self.nets], 0)
        assert P.shape == (2, 4, 340, self.D) and mu_full.shape == (4, 2748, self.D)
        pred = np.concatenate([p.reshape(-1, self.D) for p in P for _ in range(4)])
        true = np.concatenate([z_proxy[:, cal, r].reshape(-1, self.D) for _ in P for r in range(4)])
        self.pack = E.fit_eigenpack(E.residual_cov(z_full), mu_full.reshape(-1, self.D), pred, true, n=1)
        self.fit = float(np.mean([np.corrcoef(mu_full[s].ravel(), z_full[s].mean(1).ravel())[0, 1] for s in range(4)]))

    def templates(self, gray):
        """Predicted responses (4 sessions, N, D) to exact 8-bit grayscale images / 255, 9-shift TTA."""
        assert gray.dtype == np.uint8 and gray.shape[1:] == (64, 64)
        x = self.E.tensor(gray[:, None].astype(np.float32) / 255.0)
        return np.mean([self.E.predict(n, x, tta=True, shared=False) for n in self.nets], 0)

    def ll(self, templates, name="R20", perm=None):
        """(4 sessions, 340, N) log-likelihood of the mean of the trial slice under each template."""
        z = test_trials(self.m)[:, :, SLICES[name]].astype(np.float64)     # float64: likelihood rows must not depend on row order
        if perm is not None:
            z = np.stack([z[s][perm[s]] for s in range(4)])
        pack = dict(self.pack, n=z.shape[2])
        pack["V"] = np.einsum("dk,de,ek->k", pack["basis"], self.E.residual_cov(z), pack["basis"]).clip(0.02)
        return np.stack([self.E.ll_calibrated_eigen(z[s].mean(1), templates[s], pack) for s in range(4)])


def full_nets(m):
    """The ten full encoders only (the calibration pack is read from disk)."""
    import torch
    import scripts.exp228_whitened_v1_cnn as E
    nets = []
    for seed in F.FULL_SEEDS:
        state = torch.load(F.CKPT / f"{m}-full{seed}.pt", map_location="cpu", weights_only=True)
        assert len(state["losses"]) == E.FULL_EPOCHS
        net = B.encoder(m)
        net.load_state_dict(state["model"])
        nets.append(net)
    return nets


def templates_of(nets, gray):
    import scripts.exp228_whitened_v1_cnn as E
    assert gray.dtype == np.uint8 and gray.shape[1:] == (64, 64)
    x = E.tensor(gray[:, None].astype(np.float32) / 255.0)
    return np.mean([E.predict(n, x, tta=True, shared=False) for n in nets], 0)


def ll_saved(m, templates, name="R20", out=Path("runs/fab03_t1_cleanroom")):
    """Likelihood from saved templates and the saved calibration pack (no network needed)."""
    import scripts.exp228_whitened_v1_cnn as E
    with np.load(out / f"pack_{m}.npz") as z:
        pack = {k: z[k] for k in z.files}
    q = test_trials(m)[:, :, SLICES[name]].astype(np.float64)
    pack["n"] = q.shape[2]
    pack["V"] = np.einsum("dk,de,ek->k", pack["basis"], E.residual_cov(q), pack["basis"]).clip(0.02)
    return np.stack([E.ll_calibrated_eigen(q[s].mean(1), templates[s], pack) for s in range(4)])
