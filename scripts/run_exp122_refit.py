#!/usr/bin/env python3
"""EXP122 Stage-3 FULL REFIT (Task 2 only) — runs ONLY after the multi-fold gate file allows it.

Train days s1..s4 (2,748 glyphs × 4 repeats), target = unlabeled test/task2 session5. Hyper-parameters are the
per-fold inner-LODO locks consolidated across the 4 CV folds (no test-set tuning is possible: no labels exist).
Output: .cache_tmp/exp122_refit/t2_{mouse}.npz (ids, idx_new, idx_shipped). NEVER uploads anything."""
from __future__ import annotations

import ast
import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, "/Volumes/pics/kaggle/SiClink/Untitled")
os.chdir("/Volumes/pics/kaggle/SiClink/Untitled")

import numpy as np
import torch
from torch import nn  # noqa: F401  (used by exec'd Matcher definition)
from torch.nn import functional as F  # noqa: F401

import scripts.run_exp122_t2_crossday as r122
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence
from scripts.exp50_temporal_filters import project, time_bank, time_components  # noqa: F401
from siclink.exp112_aligned9u_twin.features import _corr_cols, fit_profile, raw_Y9_unscaled, standardize_flat
from siclink.exp121_core.common import MASTER, MICE, ROOT, RUNS, SESSIONS, _block_counts, _catalog, build_x10, clean, fold_ctx, load_train, log
from siclink.exp121_core.metric import DEV, Metric, n_params, neighbour_targets
from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
DRY = os.environ.get("EXP122_REFIT_DRYRUN") == "1"  # parity checks only: NO training, NO predictions written
if DRY:
    GATE = dict(refit_lock=None)
else:
    GATE = json.loads((RUNS / f"exp122_t2_crossday/STAGE3_T2{os.environ.get('VARIANT', '')}.json").read_text())
    assert GATE["package_allowed"] is True, f"multi-fold gate did NOT clear — refit forbidden: {GATE['gate']}"
CACHE = ROOT / ".cache_tmp/exp122_refit"
SAFE = ROOT / ".cache_tmp/exp100_safe"
CACHE.mkdir(parents=True, exist_ok=True)
G = 2748
r122.G = G  # Cfg / train read the bank size from the module global
SEEDS = (0, 1, 2, 3, 4)
tens, zrow, Cfg, HP = r122.tens, r122.zrow, r122.Cfg, r122.HP


def definitions(path, names):
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if getattr(n, "name", None) in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), globals())


definitions("scripts/exp76_match.py", ["Matcher", "embed"])
definitions("siclink/exp97_guns/part_b.py", ["neural_features"])


def x10_generic(raws, bursts, n_train):
    """Same maths as common.build_x10 / features.build_bank_Y9 for n_train labelled days + 1 unlabeled target day."""
    fit_reps = [0, 1, 2, 3]
    S = len(raws)
    assert S == n_train + 1
    Gn, _, U, _ = raws[0].shape
    profile = fit_profile(raws[:n_train], fit_reps)
    days = [time_bank(raws[s][:, fit_reps], profile)[1].reshape(Gn, 4, U, 8) for s in range(n_train)]
    filt = time_components(days, task="t3")
    flat_fit = np.concatenate([raw_Y9_unscaled(raws[s][:, fit_reps], profile, filt) for s in range(n_train)], 1).reshape(Gn, -1, U * 9)
    mu = flat_fit.mean((0, 1))
    sd = np.maximum(flat_fit.std((0, 1)), 1e-4)
    Y9 = []
    for s in range(S):
        Yu = raw_Y9_unscaled(raws[s], profile, filt)
        flat = Yu.reshape(Gn, 4, U * 9)
        Yn = standardize_flat(flat, mu=mu, sd=sd)[0] if s < n_train else standardize_flat(flat, noise_correct=True, fit_R=4)[0]
        Y9.append(Yn.reshape(Gn, 4, U, 9))
    fit_std = ((flat_fit - mu) / sd).astype(np.float32)
    half = max(1, fit_std.shape[1] // 2)
    r_tr = np.clip(_corr_cols(fit_std[:, :half].mean(1), fit_std[:, half:].mean(1)), 0.0, 1.0)
    sw = (np.clip(r_tr, 0.01, 1.0) ** 0.375).astype(np.float64).reshape(1, 1, U, 9).astype(np.float32)
    bz = [2 * np.sqrt(b + 0.375) for b in bursts]
    fit = np.concatenate([bz[s][:, fit_reps] for s in range(n_train)], 1)
    bmu, bsd = fit.mean((0, 1)), np.maximum(fit.std((0, 1)), 0.05)
    h = fit.shape[1] // 2
    zf = (fit - bmu) / bsd
    swb = (np.clip(np.clip(_corr_cols(zf[:, :h].mean(1), zf[:, h:].mean(1)), 0.0, 1.0), 0.01, 1.0) ** 0.375).astype(np.float32)
    out = []
    for s in range(S):
        b = (bz[s] - bmu) / bsd if s < n_train else (bz[s] - bz[s].mean((0, 1))) / np.maximum(bz[s].std((0, 1)), 0.05)
        x = np.concatenate([Y9[s] * sw, (b * swb)[..., None]], -1).astype(np.float32)
        out.append(x - (x[:, fit_reps].mean((0, 1)) if s < n_train else x.mean((0, 1))))
    return out


def load_task2(mouse):
    root, blocks = _catalog()
    e = next(b for b in blocks if b.get("task") == "task2" and b["mouse"] == mouse and b["session"] == "session5")
    X, B, d = _block_counts(root / e["path"], int(e["n_units"]))
    gp = d["group_ptr"]
    assert len(gp) == G + 1 and (np.diff(gp) == 4).all()
    ids = np.asarray(d["sample_ids"]).astype(str)
    assert len(ids) == G == len(set(ids.tolist()))
    return X.reshape(G, 4, -1, 25), B.reshape(G, 4, -1), ids


def main():
    t0 = time.time()
    lock = GATE["refit_lock"]
    log(f"REFIT LOCK (consolidated inner-LODO locks of 4 CV folds): {lock}")
    # ── feature-builder parity: generic builder must reproduce the CV features of fold 0 exactly ──
    ctx = fold_ctx(0)
    for mouse in MICE:
        sess = [*ctx["train_sessions"], ctx["heldout_session"]]
        rb = [load_train(mouse, s) for s in sess]
        mine = x10_generic([a[0][ctx["ids"]].astype(np.float32) for a in rb], [a[1][ctx["ids"]].astype(np.float32) for a in rb], 3)
        ref, _ = build_x10(mouse, ctx, [0, 1, 2, 3], "r0123")
        err = max(float(np.abs(a - b).max()) for a, b in zip(mine, ref))
        assert err < 1e-4, f"x10_generic parity FAILED for {mouse}: {err}"
        log(f"x10_generic parity vs CV fold-0 features {mouse}: maxabs={err:.2e}")
    root = ROOT / "data/official_dataset"
    pics = ((np.load(root / "train/pictures.npz")["images"] >= 128) * 255).astype("B")
    assert pics.shape == (G, 64, 64)
    U2 = np.asarray(np.load(RUNS / "exp40_expected_utility/utility_ffull.npy"), np.float32)
    assert U2.shape == (G, G)
    nb = neighbour_targets(U2)
    kp = CACHE / "kernel_full.npz"
    if kp.exists():
        H = np.load(kp)["H"]
    else:
        import base64
        import zlib

        from scripts.exp32_promoted import prepare_stimuli

        cand = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(
            Path("siclink/exp28_krr_assign/data/CAND_BITS.b64").read_text())), dtype="B")).reshape(340, 64, 64) * 255
        kernel, _ = prepare_stimuli(pics, cand)
        H = (kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32)
        np.savez(kp, H=H)
    assert H.shape == (G, G)
    H = tens(H)
    ink = pics.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    rep = dict(experiment="EXP122_REFIT_T2", variant=os.environ.get("VARIANT", ""), lock=lock, mice={})
    for mi, mouse in enumerate(MICE):
        out = CACHE / f"t2_{mouse}.npz"
        tr = [load_train(mouse, s) for s in SESSIONS]
        xt, bt, ids = load_task2(mouse)
        ship = np.load(SAFE / f"t2_{mouse}.npz")
        assert np.array_equal(ids, ship["ids"].astype(str)), "task2 sample_id order differs from the shipped refit"
        raws = [a[0].astype(np.float32) for a in tr] + [xt.astype(np.float32)]
        uw = [unit_w_dead(split_half_reliability(r), 0.25) for r in raws]
        assert np.allclose(uw[4], ship["uw"]), "target-day dead weights differ from the shipped refit"
        # ── shipped T2_1 logits (α = 0 anchor) must reproduce the shipped decoded ids exactly ──
        xs = [neural_features(v, uw[4]) for v in raws[:4]]
        net0 = Matcher([v.shape[-1] for v in xs])
        net0.load_state_dict(torch.load(SAFE / f"t2_{mouse}_matcher.pt", map_location="cpu", weights_only=True))
        net0.eval()
        emb = lambda v: embed(net0, v, v.mean((0, 1)), np.maximum(v.std((0, 1)), 0.12))
        gal = np.mean([emb(v) for v in xs], 0)
        gal /= np.maximum(np.linalg.norm(gal, axis=1, keepdims=True), 1e-7)
        LB = add_evidence(np.load(SAFE / f"t2_{mouse}_locked.npy"), emb(neural_features(raws[4], uw[4])) @ gal.T, 0.15).astype("f")
        pred0 = (posterior(LB, 0.17) @ U2.T).argmax(1)
        n_bad = int((pred0 != ship["idx"]).sum())
        assert n_bad == 0, f"α=0 anchor does NOT reproduce shipped Task-2 ids for {mouse}: {n_bad} rows differ"
        log(f"{mouse} α=0 anchor parity: regenerated T2_1 ids == shipped ids (2748/2748)")
        if DRY:
            continue
        X = x10_generic(raws, [a[1].astype(np.float32) for a in tr] + [bt.astype(np.float32)], 4)
        X = [x.reshape(G, 4, -1) for x in X]
        sd = [x.std((0, 1)) for x in X]
        refsd = np.mean(sd[:4], 0)
        X = [tens((x / np.maximum(s, 1e-6) * refsd).astype(np.float32)) for x, s in zip(X, sd)]
        Uu = X[0].shape[-1] // 10
        cfgs = [Cfg(X, uw[d], d, [s for s in range(4) if s != d], [0, 1, 2, 3], H) for d in range(4)]
        ct = Cfg(X, uw[4], 4, [0, 1, 2, 3], [0, 1, 2, 3], H)
        assert all(4 not in c.sources and c.target != 4 for c in cfgs)
        e_star = int(lock["epoch"][mouse])
        S, losses = [], []
        for seed in SEEDS:
            ck = CACHE / f"net_{mouse}_s{seed}.pt"
            if ck.exists():
                blob = torch.load(ck, map_location="cpu", weights_only=False)
                net = Metric(Uu, p_unit=HP["p_unit"], gain_sd=HP["gain_sd"], width=HP["width"], p_res=HP["p_res"]).to(DEV)
                net.load_state_dict(blob["state"])
                net.eval()
                hist = blob["hist"]
            else:
                net, hist, _ = r122.train(cfgs, Uu, seed, e_star, ink, nb)
                torch.save(dict(state=net.state_dict(), hist=hist), ck)
            assert hist[-1] < hist[0], "refit loss did not decrease"
            losses.append([hist[0], hist[-1]])
            S.append(r122.resid(net, ct, ink))
            log(f"{mouse} refit seed {seed}: loss {hist[0]:.3f}→{hist[-1]:.3f} ({(time.time() - t0) / 60:.1f} min)")
        Z = zrow(torch.stack(S).mean(0)).cpu().numpy()
        perm = np.random.default_rng(0).permutation(G)
        a = r122.resid(net, ct, ink, Q=ct.Q[tens(perm)]).cpu().numpy()
        b = r122.resid(net, ct, ink).cpu().numpy()[perm]
        assert np.allclose(a, b, atol=1e-4)
        Zl = ct.lz().cpu().numpy()  # closed-form 10·U Σ_day_drift KRR-LDA evidence (used only when the locked γ2 > 0)
        fused = add_evidence(LB, Z, float(lock["gamma"]))
        g2 = float(lock.get("gamma2", 0.0))
        if g2:
            fused = fused + g2 * add_evidence(LB, Zl, None)
        pred = (posterior(fused.astype(np.float32), float(lock["tau"])) @ U2.T).argmax(1)
        np.savez(out, ids=ids, idx=pred, idx_shipped=ship["idx"], uw=uw[4])
        m = rep["mice"][mouse] = dict(params=n_params(net), losses=losses, epoch=e_star,
                                      flip_pct=float((pred != ship["idx"]).mean() * 100),
                                      unique_new=int(len(np.unique(pred))), unique_shipped=int(len(np.unique(ship["idx"]))),
                                      max_freq_new=int(np.bincount(pred).max()), max_freq_shipped=int(np.bincount(ship["idx"]).max()),
                                      fast_utility_new_vs_shipped=float(U2[pred, ship["idx"]].mean()),
                                      row_perm_err=float(np.abs(a - b).max()))
        log(f"{mouse} REFIT done {m}")
    if DRY:
        log("DRY RUN parity checks passed (nothing trained, nothing written)")
        return
    rep["wall_min"] = (time.time() - t0) / 60
    (RUNS / "exp122_t2_crossday/REPORT_refit.json").write_text(json.dumps(clean(rep), indent=1))
    log("refit complete")


if __name__ == "__main__":
    main()
