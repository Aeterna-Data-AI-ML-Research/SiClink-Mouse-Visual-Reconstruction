"""FAB-03: the shipped Task 1 evidence for an arbitrary candidate bank on the public Task 1 blocks.

`L79` is the promoted EXP79 engine (KRR templates, spatial Gaussian evidence, cross-session
refinement). `L84` is the EXP84-v4 forward twin. They are mixed as `Arm_B_iso` (weight 0.5 for
mice1, 0.1 for mice2), exactly as `scripts/run_exp85_refit2748.py` does. Every term is computed
per candidate column, so the bank may hold any number of 64x64 renders.

The n=2,748 twin refit that the live package used is no longer on disk; the twin here is the
EXP84-v4 bag (`.cache_tmp/exp84_v4/fold*.pt.bak_vol`). `parity()` measures what that costs.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401

ROOT = Path("data/official_dataset")
MICE = ("mice1", "mice2")
UNITS = dict(mice1=134, mice2=78)
SLICES = dict(R20=slice(0, 20), R10a=slice(0, 10), R10b=slice(10, 20))
ALPHA_ISO = json.loads(Path("runs/exp85_v4_audit/stage1/REPORT_stage1.json").read_text())["selects"]["iso"]
_mem: dict = {}


def blocks():
    """Public Task 1 blocks in msi order: mice1 sessions 1-4, then mice2 sessions 1-4."""
    return [(m, s) for m in MICE for s in range(4)]


def recordings(mouse):
    """Training arrays (2748, 4, U, 25) per session and Task 1 arrays (340, 20, U, 25) with sample ids."""
    if ("rec", mouse) not in _mem:
        from scripts.exp32_promoted import read_recording
        entries = json.loads((ROOT / "catalog.json").read_text())["blocks"]

        def pick(**kw):
            return next(e for e in entries if all(e.get(k) == v for k, v in kw.items()))
        train = [read_recording(ROOT, pick(split="train", mouse=mouse, session=f"session{d}"))[0] for d in range(1, 5)]
        task1 = [read_recording(ROOT, pick(task="task1", mouse=mouse, session=f"session{d}")) for d in range(1, 5)]
        for raw, ids in task1:
            assert raw.shape == (340, 20, UNITS[mouse], 25) and len(ids) == 340
        _mem["rec", mouse] = train, [r for r, _ in task1], [np.asarray([str(s) for s in i]) for _, i in task1]
    return _mem["rec", mouse]


def sample_ids():
    return np.stack([recordings(m)[2][s] for m, s in blocks()])


def task1_raw(mouse):
    """Task 1 arrays per session; `_mem["perm"]` (8, 340) reorders the query rows (invariance gate only)."""
    raw = recordings(mouse)[1]
    perm = _mem.get("perm")
    return raw if perm is None else [r[perm[4 * MICE.index(mouse) + s]] for s, r in enumerate(raw)]


def known_binary():
    pics = np.load(ROOT / "train/pictures.npz")["images"]
    return np.uint8(pics >= 128) * 255


def kernel_for(bank_bin):
    """Stimulus kernel between the 2,748 training glyphs and `bank_bin` (N, 64, 64) in {0, 255}."""
    from scripts.exp39_spatial_evidence import spatial_operators
    from scripts.run_exp32_overnight import make_kernel, rich_features
    assert bank_bin.dtype == np.uint8 and bank_bin.shape[1:] == (64, 64) and set(np.unique(bank_bin)) <= {0, 255}
    images = np.concatenate([known_binary(), bank_bin]).astype("f") / 255
    ids, unknown = np.arange(2748), np.arange(2748, len(images))
    kernel = make_kernel(rich_features(images), ids, unknown)
    kernel["spatial_ops"] = spatial_operators(images, ids, unknown, kernel)
    return kernel


def l79(kernel, names=("R20",), refine=True):
    """EXP79 logits per block, (8, 340, N) for each trial slice. `refine=False` skips the
    cross-session self-training step, which is only defined for a one-to-one (square) bank."""
    from scripts.exp32_gaussian import add_evidence
    from scripts.exp32_promoted import latency_features, refine_unseen
    from scripts.exp39_spatial_evidence import SpatialEvidence
    from scripts.exp50_temporal_filters import time_bank
    from scripts.run_exp29_gain39_timing import gain_ll
    from siclink.exp28_krr_assign.features import krr, reliability
    out = {n: [] for n in names}
    for mouse in MICE:
        train, task1 = recordings(mouse)[0], task1_raw(mouse)
        if ("fit", mouse) not in _mem:
            profiles = [raw.reshape(-1, *raw.shape[-2:]).mean(0) for raw in train]
            fit = [time_bank(raw, p)[0] for raw, p in zip(train, profiles)]
            means = [x.mean(1) for x in fit]
            weights = [reliability(m, x[:, 0], kernel, power=0.5) for m, x in zip(means, fit)]   # known glyphs only
            _mem["fit", mouse] = profiles, fit, means, weights
        profiles, fit, means, weights = _mem["fit", mouse]
        gains = [m.mean(0) for m in means]
        pu = krr(np.mean([m / np.maximum(g, 0.001) for m, g in zip(means, gains)], 0), kernel)[1]
        rates = [0.5 * (krr(m, kernel)[1] + pu * g) for m, g in zip(means, gains)]
        gaussian = SpatialEvidence(fit, kernel, kernel["spatial_ops"])
        for name in names:
            trials = [latency_features(raw[:, SLICES[name]], p) for raw, p in zip(task1, profiles)]
            counts = [q.sum(1) for q in trials]
            aux = [gaussian.score(q, i, weights[i], True) for i, q in enumerate(trials)]
            if refine:
                _, logits = refine_unseen(counts, rates, weights, aux, int(trials[0].shape[1]), return_logits=True)
            else:
                logits = [add_evidence(gain_ll(c, r, w), g, 1.5) for c, r, w, g in zip(counts, rates, weights, aux)]
            out[name] += [np.asarray(x, np.float32) for x in logits]
    return {n: np.stack(v) for n, v in out.items()}


def twin_models():
    if "twin" not in _mem:
        import torch
        from siclink.exp84_forward_v1_twin.v4_data import N_WINDOWS
        from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4
        models = []
        for f in range(5):
            blob = torch.load(f".cache_tmp/exp84_v4/fold{f}.pt.bak_vol", map_location="cpu", weights_only=False)
            net = JointTwinV4(UNITS, dict(mice1=4, mice2=4), n_windows=N_WINDOWS, width=48)
            net.load_state_dict(blob["state"])
            models.append(net.eval())
        with np.load(".cache_tmp/exp85_stage1/rel_v4_power05.npz") as z:
            _mem["twin"] = models, {m: z[m].astype(np.float32) for m in MICE}
    return _mem["twin"]


def l84(bank_bin, names=("R20",)):
    """EXP84-v4 twin logits per block, (8, 340, N) for each trial slice."""
    import torch
    from siclink.exp84_forward_v1_twin.v4_data import build_glyph16, window_counts
    from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np
    from siclink.exp84_forward_v1_twin.v4_train import predict_rates_bag
    models, rel = twin_models()
    cpu = torch.device("cpu")
    g16 = build_glyph16(bank_bin, cpu)
    out = {n: [] for n in names}
    for mouse, s in blocks():
        rates = predict_rates_bag(models, g16, mouse, s, cpu)
        raw = task1_raw(mouse)[s]
        for name in names:
            q = window_counts(raw[:, SLICES[name]].mean(1))
            out[name].append(gain_invariant_poisson_ll_np(q, rates, rel[mouse]).astype(np.float32))
    return {n: np.stack(v) for n, v in out.items()}


def double_center(x):
    x = x.astype(np.float64)
    return x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + x.mean()


def arm_b_iso(L79, L84):
    """`scale_L84_per_block_dc` + `fuse_iso` of run_exp85_refit2748.py."""
    out = []
    for b, (mouse, _) in enumerate(blocks()):
        base = L79[b].astype(np.float64)
        twin = (L84[b].astype(np.float64) * (double_center(L79[b]).astype(np.float32).std()
                                             / (double_center(L84[b]).astype(np.float32).std() + 1e-6))).astype(np.float32)
        a = ALPHA_ISO[mouse]["alpha"]
        mix = ((1.0 - a) * base + a * twin.astype(np.float64)).astype(np.float32)
        out.append((mix.astype(np.float64) * (float(np.std(base)) / (float(np.std(mix.astype(np.float64))) + 1e-6))).astype(np.float32))
    return np.stack(out)


def shipped(bank_bin, names=("R20",), refine=True, kernel=None):
    kernel = kernel_for(bank_bin) if kernel is None else kernel
    a, b = l79(kernel, names, refine), l84(bank_bin, names)
    return {n: arm_b_iso(a[n], b[n]) for n in names}, a


# ───────────────────────── the shipped CAND bank and archive parity ─────────────────────────
def cand_bank():
    """Shipped candidate identities with the team's own Noto renders (parity only)."""
    from scripts.exp79_font_raster import published, render
    lock = json.loads(Path("submissions/exp79_task1_raster/LOCK.json").read_text())
    codes = [ord(c) for c in lock["candidate_characters"]]
    assert len(codes) == 340
    return lock["candidate_characters"], published(codes).astype(np.uint8), np.uint8(render(codes, tuple(lock["config"])) >= 128) * 255


def forest_utility(bank_bin):
    from scripts.exp40_portable import pair_utility_matrix
    return np.asarray(pair_utility_matrix(bank_bin, dict(np.load("runs/exp40_expected_utility/forest_ffull.npz"))), np.float32)


def decode(logits, util, tau):
    """Shipped decision: doubly normalised posterior at `tau`, then expected-utility choice."""
    from scripts.exp32_expected_ocf import posterior
    return np.stack([(posterior(x, tau if np.isscalar(tau) else tau[b // 4]) @ util.T).argmax(1) for b, x in enumerate(logits)])


def archive_choices(zip_path, hires, ids):
    """Candidate index of every archived Task 1 PNG (rows follow `ids`)."""
    from PIL import Image
    index = {h.tobytes(): i for i, h in enumerate(hires)}
    assert len(index) == len(hires)
    out = np.empty(ids.shape, np.int64)
    with zipfile.ZipFile(zip_path) as z:
        for pos in np.ndindex(ids.shape):
            png = np.array(Image.open(io.BytesIO(z.read(f"task1/{ids[pos]}.png"))).convert("L"), np.uint8)
            out[pos] = index[png.tobytes()]
    return out


def parity():
    """Archive parity of the shipped Task 1 path on the CAND bank (no CNN term)."""
    chars, pub, hires = cand_bank()
    ids = sample_ids()
    util = forest_utility(pub)
    ref79 = archive_choices("submissions/exp79_task1_raster/submission.zip", hires, ids)
    ref85 = archive_choices("submissions/exp85_t1_v4_refit2748/submission.zip", hires, ids)
    live = archive_choices("submissions/exp121_candidate/submission.zip", hires, ids)
    fused, base = shipped(pub, ("R20",), refine=True)
    twin_only = l84(hires, ("R20",))["R20"]
    recomputed = arm_b_iso(base["R20"], twin_only)
    cached = np.load(".cache_tmp/exp100_safe/t1_full_logits.npy")          # live fused logits (n=2,748 twin)
    assert cached.shape == (8, 340, 340)
    rows = dict(
        l79_vs_exp79_archive=int((decode(base["R20"], util, 0.22) == ref79).sum()),
        w0_cached_live_logits_vs_exp85_archive=int((decode(cached, util, 0.22) == ref85).sum()),
        w0_cached_live_logits_vs_live_exp121=int((decode(cached, util, (0.16, 0.12)) == live).sum()),
        v4_twin_recomputed_vs_exp85_archive=int((decode(recomputed, util, 0.22) == ref85).sum()),
        v4_twin_recomputed_vs_live_exp121=int((decode(recomputed, util, (0.16, 0.12)) == live).sum()),
        rows=2720,
    )
    np.savez(Path("runs/fab03_t1_cleanroom") / "cand_shipped.npz", l79=base["R20"], l84=twin_only, recomputed=recomputed,
             util=util, ids=ids, live=live, exp85=ref85)
    return rows


if __name__ == "__main__":
    print(json.dumps(parity(), indent=1), flush=True)
