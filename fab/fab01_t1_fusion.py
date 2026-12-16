"""FAB-01. Task 1 (unseen glyphs): fuse the owned EXP79 evidence with EXP228 CNN evidence.

Local Mac only, no submission. One free parameter (fusion weight alpha). On fold 0 it is
selected on an inner split that treats 340 seen glyphs as unseen, and the 340 unseen glyphs
are read once at the selected alpha. Other folds (FAB_FOLD=1..3) are confirmations: alpha is
frozen at the fold-0 value and the EXP228 encoders are retrained for that fold (`train`).

    python -B -m fab.fab01_t1_fusion anchor cnn fuse                 # fold 0
    FAB_FOLD=1 python -B -m fab.fab01_t1_fusion train anchor cnn fuse
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REQUIRED_ENV = dict(COPYFILE_DISABLE="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                    PYTORCH_ENABLE_MPS_FALLBACK="1", NO_SUBMIT="True", ALLOW_KAGGLE_SUBMIT="False")
for _k, _v in REQUIRED_ENV.items():
    assert os.environ.get(_k) == _v, f"run with {_k}={_v}"

FOLD = int(os.environ.get("FAB_FOLD", "0"))
OUT = Path("fab/runs/fab01_t1_fusion") / f"f{FOLD}"
# Fold-0 encoders are the EXP228 run's own checkpoints; other folds are trained here.
CKPT = Path("runs/exp228_whitened_v1_cnn") if FOLD == 0 else Path("fab/runs") / f"cnn_f{FOLD}"
ROOT = Path("data/official_dataset")
MICE = ("mice1", "mice2")
TAU = 0.22                       # shipped EXP79 Task 1 decode temperature, not tuned here
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
TRAIN_REPS = (0, 1, 2)           # repeat 3 of seen glyphs is the outer Task 3 read: never touched
INNER_QUERY_REPS = (0, 1, 2)
OUTER_QUERY_REPS = (0, 1, 2, 3)
GATE = dict(delta=0.30, z=2.5, control=0.10)
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|+{(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def load_pix():
    sys.path.insert(0, "sources/participant_package_en")
    from src.dataloader import load_images
    pics = load_images(ROOT)
    assert pics.shape == (2748, 64, 64) and pics.dtype == np.uint8
    assert ((pics > 0) & (pics < 255)).any()
    return pics, np.uint8(pics >= 128) * 255


def splits():
    """Fold-0 ids plus the inner proxy split used when the EXP228 proxy models were trained."""
    from siclink.exp95a_core.folds import load_fold_ids
    fold = load_fold_ids(FOLD)
    seen, unseen = np.asarray(fold.seen, np.int64), np.asarray(fold.unseen, np.int64)
    days = tuple(fold.train_sessions)
    assert len(days) == 3 and fold.heldout_session not in days
    assert len(seen) == 2408 and len(unseen) == 340 and set(seen).isdisjoint(unseen)
    cal = np.sort(np.random.default_rng(22800).permutation(2408)[:340])     # positions in `seen`
    train = np.setdiff1d(np.arange(2408), cal)
    assert len(train) == 2068 and set(train).isdisjoint(cal)
    assert set(seen[cal]).isdisjoint(unseen) and 3 not in TRAIN_REPS + INNER_QUERY_REPS
    return seen, unseen, train, cal, days, [int(d[-1]) - 1 for d in days]


def forest_utility(pix_bin, ids):
    from scripts.exp40_portable import pair_utility_matrix
    forest = dict(np.load(f"runs/exp40_expected_utility/forest_f{FOLD}.npz"))
    return pair_utility_matrix(pix_bin[ids], forest).astype(np.float64)   # U[pred, truth]


# ───────────────────────── owned EXP79 evidence ─────────────────────────
def replay79(pix_bin, known, unknown, truths, query_reps, days):
    """EXP79 Task 1 logits. `truths[mouse]` is (3, n) rows of indices into `unknown`."""
    from scripts.exp32_promoted import (SpatialEvidence, krr, latency_features, make_kernel, read_recording,
                                        refine_unseen, reliability, rich_features, spatial_operators)
    bank = pix_bin.astype("f") / 255.0
    kernel = make_kernel(rich_features(bank), known, unknown)
    ops = spatial_operators(bank, known, unknown, kernel)
    blocks = json.loads((ROOT / "catalog.json").read_text())["blocks"]
    out = {}
    for m in MICE:
        raw = [read_recording(ROOT, next(e for e in blocks if e["split"] == "train" and
                                         (e["mouse"], e["session"]) == (m, day)))[0] for day in days]
        train = [x[known][:, list(TRAIN_REPS)] for x in raw]
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
        fit = [latency_features(x, p) for x, p in zip(train, profiles)]
        model = SpatialEvidence(fit, kernel, ops)
        means = [x.mean(1) for x in fit]
        gains = [v.mean(0) for v in means]
        cross = krr(np.mean([v / np.maximum(g, .001) for v, g in zip(means, gains)], 0), kernel)[1]
        w = [reliability(v, x[:, 0], kernel, power=.5) for v, x in zip(means, fit)]
        trials = [latency_features(x[unknown[t]][:, list(query_reps)], p)
                  for x, t, p in zip(raw, truths[m], profiles)]
        aux = [model.score(x, i, w[i], True) for i, x in enumerate(trials)]
        rates = [.5 * (krr(v, kernel)[1] + cross * g) for v, g in zip(means, gains)]
        _, ll = refine_unseen([x.sum(1) for x in trials], rates, w, aux, len(query_reps), return_logits=True)
        out[m] = np.stack(ll).astype(np.float64)
        assert out[m].shape == (3, len(unknown), len(unknown)) and np.isfinite(out[m]).all()
        log(f"EXP79 replay {m} done")
    return out


def stage_anchor():
    from scripts.exp32_expected_ocf import posterior
    _, pix = load_pix()
    seen, unseen, train, cal, days, _ = splits()
    arch = np.load(f"runs/exp79_font_raster/high_resolution/fold{FOLD}.npz")
    u = arch["ids"].astype(np.int64)
    np.testing.assert_array_equal(np.sort(u), np.sort(unseen))
    truth_out = {m: arch["truth"][i * 3:i * 3 + 3].astype(np.int64) for i, m in enumerate(MICE)}
    ll = replay79(pix, seen, u, truth_out, OUTER_QUERY_REPS, days)
    U = forest_utility(pix, u)
    for i, m in enumerate(MICE):
        pred = np.stack([(posterior(x, TAU) @ U.T).argmax(1) for x in ll[m]])
        np.testing.assert_array_equal(pred, arch["choice"][i * 3:i * 3 + 3])   # archived EXP79 decisions
        np.savez(OUT / f"anchor_outer_{m}.npz", ll=ll[m], truth=truth_out[m], ids=u)
    log("outer anchor: decisions identical to the EXP79 archive")

    known, unknown = seen[train], seen[cal]
    rng = np.random.default_rng(22879)
    truth_in = {m: np.stack([rng.permutation(len(cal)) for _ in days]) for m in MICE}
    ll = replay79(pix, known, unknown, truth_in, INNER_QUERY_REPS, days)
    for m in MICE:
        np.savez(OUT / f"anchor_inner_{m}.npz", ll=ll[m], truth=truth_in[m], ids=unknown)
    log("inner anchor done")


# ───────────────────────── EXP228 CNN evidence ─────────────────────────
def stage_train():
    """EXP228 encoders for a confirmation fold: same script, schedule and seeds as the fold-0 run."""
    import torch
    import scripts.exp228_whitened_v1_cnn as E
    assert FOLD != 0, "fold-0 checkpoints are the EXP228 run's own"
    assert torch.backends.mps.is_available() and E.PROXY_EPOCHS == 10 and E.FULL_EPOCHS == 12
    pics, _ = load_pix()
    seen, unseen, train, cal, days, six = splits()
    images_seen = E.tensor(pics[:, None].astype(np.float32) / 255.0)[torch.as_tensor(seen, device=E.DEVICE)]
    counts = {m: E.load_counts(m) for m in MICE}
    CKPT.mkdir(parents=True, exist_ok=True)
    E.OUT = CKPT                                   # train_model checkpoints go to fab/runs only
    for m in MICE:
        raw_tr = counts[m][six][:, seen]
        z_full, _, _ = E.zscore_train_only(raw_tr, np.arange(2408), np.arange(3))
        z_proxy, _, _ = E.zscore_train_only(raw_tr, train, np.arange(2))
        assert float(z_full[:, :, :3].std()) > 0.5
        jobs = [("proxy", s, z_proxy[:, :, :2], train, E.PROXY_EPOCHS) for s in E.PROXY_SEEDS]
        jobs += [("full", s, z_full[:, :, :3], np.arange(2408), E.FULL_EPOCHS) for s in E.FULL_SEEDS]
        for kind, seed, trials, idx, epochs in jobs:
            torch.manual_seed(seed)
            net = E.Encoder(E.UNITS[m], E.BINS).to(E.DEVICE)
            assert sum(p.numel() for p in net.parameters()) >= 300_000
            assert len(idx) == (2068 if kind == "proxy" else 2408)      # full fold, no subsampling
            E.train_model(net, images_seen, E.tensor(trials), idx, epochs, 3e-3, seed, f"{m}-{kind}{seed}")
            del net
            torch.mps.empty_cache()
    E.OUT = Path("runs/exp228_whitened_v1_cnn")   # later stages read the shared count cache from here


def stage_cnn():
    import torch
    import scripts.exp228_whitened_v1_cnn as E
    assert E.PROXY_EPOCHS == 10 and E.FULL_EPOCHS == 12
    pics, _ = load_pix()
    seen, unseen, train, cal, days, six = splits()
    images_all = E.tensor(pics[:, None].astype(np.float32) / 255.0)
    images_seen = images_all[torch.as_tensor(seen, device=E.DEVICE)]
    images_unseen = images_all[torch.as_tensor(unseen, device=E.DEVICE)]

    def load_net(m, tag, epochs):
        state = torch.load(CKPT / f"{m}-{tag}.pt", map_location="cpu", weights_only=True)
        assert state["epochs"] == epochs and len(state["losses"]) == epochs
        net = E.Encoder(E.UNITS[m], E.BINS).to(E.DEVICE)
        net.load_state_dict(state["model"])
        return net
    rng = np.random.default_rng(2281)
    perm = rng.permutation(len(cal))
    halves = (np.sort(perm[:170]), np.sort(perm[170:]))

    def project(pack, cov):
        return np.einsum("dk,de,ek->k", pack["basis"], cov, pack["basis"]).clip(0.02)

    for m in MICE:
        units = E.UNITS[m]
        D = units * E.BINS
        raw_all = E.load_counts(m)
        raw_tr = raw_all[six][:, seen]
        z_full, mu_tr, sd_full = E.zscore_train_only(raw_tr, np.arange(2408), np.arange(3))
        z_proxy, _, _ = E.zscore_train_only(raw_tr, train, np.arange(2))
        z_unseen = ((raw_all[six][:, unseen] - mu_tr) / sd_full).astype(np.float32)
        cache = OUT / f"proxy_pred_{m}.npy"
        if cache.exists():
            P = np.load(cache)
        else:
            P = np.stack([E.predict(load_net(m, f"proxy{seed}", E.PROXY_EPOCHS), images_seen, tta=True, shared=False)
                          for seed in E.PROXY_SEEDS])
            np.save(cache, P)
        assert P.shape == (2, 3, 2408, D)
        mu_proxy = P.mean(0)
        if not (CKPT / f"{m}_mu.npz").exists():
            assert FOLD != 0
            nets = [load_net(m, f"full{seed}", E.FULL_EPOCHS) for seed in E.FULL_SEEDS]
            np.savez(CKPT / f"{m}_mu.npz",
                     mu_full=np.mean([E.predict(n, images_seen, tta=True, shared=False) for n in nets], 0),
                     mu_unseen=np.mean([E.predict(n, images_unseen, tta=True, shared=False) for n in nets], 0))
            del nets
        with np.load(CKPT / f"{m}_mu.npz") as z:
            mu_full, mu_unseen = z["mu_full"], z["mu_unseen"]
        assert mu_full.shape == (3, 2408, D) and mu_unseen.shape == (3, 340, D)

        def pack_for(S, templates, glyphs):
            pred = np.concatenate([p[:, glyphs].reshape(-1, D) for p in P])
            true = np.concatenate([z_proxy[:, glyphs, 2].reshape(-1, D)] * len(P))
            return E.fit_eigenpack(S, templates.reshape(-1, D), pred, true, n=1)

        # Outer: full-data models, calibration on all 340 proxy glyphs (never the unseen glyphs).
        pack = pack_for(E.residual_cov(z_full[:, :, :3]), mu_full, cal)
        pack["n"] = len(OUTER_QUERY_REPS)
        pack["V"] = project(pack, E.residual_cov(z_unseen))          # label-free within-query residuals
        outer = np.stack([E.ll_calibrated_eigen(z_unseen[s].mean(1), mu_unseen[s], pack) for s in range(3)])
        kappa_outer = pack["kappa"]

        # Inner: proxy models never saw the 340 proxy glyphs; calibration is cross-fitted by halves.
        zq = z_proxy[:, cal][:, :, list(INNER_QUERY_REPS)]
        S_in = E.residual_cov(z_proxy[:, train][:, :, :2])
        inner = np.full((3, len(cal), len(cal)), np.nan)
        for fit_half, eval_half in (halves, halves[::-1]):
            pack = pack_for(S_in, mu_proxy[:, train], cal[fit_half])
            pack["n"] = len(INNER_QUERY_REPS)
            pack["V"] = project(pack, E.residual_cov(zq))
            for s in range(3):
                inner[s, eval_half] = E.ll_calibrated_eigen(zq[s, eval_half].mean(1), mu_proxy[s][cal], pack)
        assert np.isfinite(inner).all() and np.isfinite(outer).all()
        np.savez(OUT / f"cnn_{m}.npz", outer=outer, inner=inner, outer_ids=unseen, inner_ids=seen[cal])
        log(f"CNN evidence {m}: kappa outer={kappa_outer} inner={pack['kappa']} shapes {inner.shape} {outer.shape}")


# ───────────────────────── fusion, selection, single outer read ─────────────────────────
def rowz(x):
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-8)


def fuse(base, other, alpha):
    """Owned stacking convention (`add_evidence`): extra evidence rescaled to the base row spread."""
    if alpha == 0:
        return base
    return base + alpha * rowz(other) * base.std(1, keepdims=True)


def decode(logits, U):
    from scripts.exp32_expected_ocf import posterior
    p = posterior(logits, TAU)
    return (p @ U.T).argmax(1), p


def aligned(cnn, cnn_ids, ids, truth):
    """CNN block stored in `cnn_ids` order → rows follow `truth`, columns follow `ids`."""
    pos = {g: i for i, g in enumerate(cnn_ids.tolist())}
    col = np.array([pos[g] for g in ids.tolist()])
    return cnn[col[truth]][:, col]


def stage_fuse():
    from fab.ocf_pool import ExactTable
    from siclink.paired_gate import paired_sample_bootstrap_z
    _, pix = load_pix()
    seen, unseen, train, cal, days, _ = splits()
    data = {}
    for m in MICE:
        a_in, a_out = np.load(OUT / f"anchor_inner_{m}.npz"), np.load(OUT / f"anchor_outer_{m}.npz")
        c = np.load(OUT / f"cnn_{m}.npz")
        np.testing.assert_array_equal(a_in["ids"], seen[cal])
        assert set(a_in["ids"]).isdisjoint(a_out["ids"])
        data[m] = dict(
            inner=(a_in["ll"], a_in["truth"], [aligned(c["inner"][s], c["inner_ids"], a_in["ids"], a_in["truth"][s]) for s in range(3)]),
            outer=(a_out["ll"], a_out["truth"], [aligned(c["outer"][s], c["outer_ids"], a_out["ids"], a_out["truth"][s]) for s in range(3)]),
        )
    ids_in, ids_out = seen[cal], np.load(OUT / f"anchor_outer_{MICE[0]}.npz")["ids"]
    U_in, U_out = forest_utility(pix, ids_in), forest_utility(pix, ids_out)

    # Row-permutation equivariance of the fused decode.
    base, truth, extra = data["mice1"]["inner"]
    perm = np.random.default_rng(0).permutation(len(ids_in))
    ref = decode(fuse(base[0], extra[0], 1.0), U_in)[0]
    np.testing.assert_array_equal(decode(fuse(base[0][perm], extra[0][perm], 1.0), U_in)[0], ref[perm])

    # Inner selection: forest expected utility of the MBR decision (the shipped decision criterion).
    inner = {}
    for alpha in ALPHAS:
        rows = {}
        for m in MICE:
            base, truth, extra = data[m]["inner"]
            util, top = [], []
            for s in range(3):
                pred, p = decode(fuse(base[s], extra[s], alpha), U_in)
                util.append(U_in[pred, truth[s]].mean())
                top.append((p.argmax(1) == truth[s]).mean() * 100)
            rows[m] = dict(utility=float(np.mean(util)), top1=float(np.mean(top)))
        rows["mean"] = float(np.mean([rows[m]["utility"] for m in MICE]))
        inner[alpha] = rows
        log(f"inner alpha={alpha:<4} utility={rows['mean']:.3f} "
            + " ".join(f"{m}:{rows[m]['utility']:.2f}/top1 {rows[m]['top1']:.1f}" for m in MICE))
    inner_best = max(ALPHAS, key=lambda a: (inner[a]["mean"], -a))
    if FOLD == 0:
        star = inner_best
    else:       # confirmation fold: nothing is selected here
        star = json.loads(Path("fab/runs/fab01_t1_fusion/f0/REPORT_fab01.json").read_text())["alpha_star"]
    inner_gain = inner[star]["mean"] - inner[0.0]["mean"]
    log(f"alpha*={star} ({'inner-selected' if FOLD == 0 else 'frozen from fold 0'}) "
        f"inner gain={inner_gain:+.3f} inner best={inner_best}")

    report = dict(experiment="FAB01_T1_FUSION_EXP79_PLUS_EXP228_CNN", fold=FOLD, NO_SUBMIT=True,
                  ALLOW_KAGGLE_SUBMIT=False, tau=TAU, alphas=list(ALPHAS), gate=GATE,
                  inner={str(a): v for a, v in inner.items()}, alpha_star=star, inner_gain=inner_gain,
                  alpha_source="inner selection" if FOLD == 0 else "frozen from fold 0", days=list(days))
    if star == 0.0:
        report["verdict"] = "KILL_INNER"
        (OUT / "REPORT_fab01.json").write_text(json.dumps(report, indent=2))
        log("KILL_INNER: no positive inner signal; outer glyphs not read")
        return

    # Single outer read at alpha*; the remaining arms are declared controls / transfers, not selections.
    table = ExactTable(pix, Path("fab/runs/ocf_extra.npz"))
    report["memo_check_max_err"] = table.verify()
    shuffle = np.random.default_rng(22880).permutation(len(ids_out))
    arms = {"EXP79": lambda b, e, l: b,
            "FUSED": lambda b, e, l: fuse(b, e, star),
            "CNN_ONLY": lambda b, e, l: rowz(e) * b.std(1, keepdims=True),
            "CONTROL_SHUFFLED_CNN": lambda b, e, l: fuse(b, e[:, shuffle], star)}
    family_l = None
    if FOLD == 0:   # long-run EXP228B logits exist for fold 0 only
        family_l = {m: [np.load(f"runs/exp228b_calib_repair/LL_t1_Pure_{m}_{s}.npy").astype(np.float64)
                        for s in range(3)] for m in MICE}
        arms["TRANSFER_LONGRUN_CNN"] = lambda b, e, l: fuse(b, l, star)
        arms["TRANSFER_BOTH_CNN"] = lambda b, e, l: fuse(b, rowz(e) + rowz(l), star)
    for a in ALPHAS:
        if a not in (0.0, star):
            arms[f"DIAG_alpha_{a}"] = (lambda b, e, l, a=a: fuse(b, e, a))
    scores, tops = {k: {} for k in arms}, {k: {} for k in arms}
    for m in MICE:
        base, truth, extra = data[m]["outer"]
        long = [aligned(family_l[m][s], unseen, ids_out, truth[s]) if family_l else None for s in range(3)]
        for name, build in arms.items():
            block, top = [], []
            for s in range(3):
                pred, p = decode(build(base[s], extra[s], long[s]), U_out)
                sc = table.score(ids_out[pred], ids_out[truth[s]])
                block.append(sc[np.argsort(truth[s])])          # glyph-aligned for pairing
                top.append((p.argmax(1) == truth[s]).mean() * 100)
            scores[name][m], tops[name][m] = np.stack(block), float(np.mean(top))
        log(f"outer scored {m}")

    def glyph(name, mice=MICE):
        return np.mean([scores[name][m].mean(0) for m in mice], 0)

    rows = {}
    for name in arms:
        z = paired_sample_bootstrap_z(glyph(name), glyph("EXP79"), seed=228)
        per = {m: paired_sample_bootstrap_z(glyph(name, (m,)), glyph("EXP79", (m,)), seed=228) for m in MICE}
        rows[name] = dict(ocf={m: float(scores[name][m].mean()) for m in MICE},
                          ocf_mean=float(np.mean([scores[name][m].mean() for m in MICE])),
                          top1=tops[name], delta=z["delta_mean"], z=z["z"], ci95=z["ci95"],
                          delta_by_mouse={m: per[m]["delta_mean"] for m in MICE},
                          z_by_mouse={m: per[m]["z"] for m in MICE})
        log(f"{name:<22} ocf {rows[name]['ocf']['mice1']:.3f}/{rows[name]['ocf']['mice2']:.3f}/"
            f"{rows[name]['ocf_mean']:.3f} top1 {tops[name]['mice1']:.1f}/{tops[name]['mice2']:.1f} "
            f"delta {z['delta_mean']:+.3f} z {z['z']:+.2f}")
    f, c = rows["FUSED"], rows["CONTROL_SHUFFLED_CNN"]
    passed = dict(delta=f["delta"] >= GATE["delta"], z=f["z"] >= GATE["z"],
                  both_mice=min(f["delta_by_mouse"].values()) >= 0, control=c["delta"] <= GATE["control"])
    report.update(outer=rows, passed=passed, fresh_exact_pairs=table.fresh,
                  archived_exp79_rendered_ocf=json.loads(Path(
                      f"runs/exp79_font_raster/high_resolution/fold{FOLD}.json").read_text())["ocf"],
                  scoring="official exact PNG OCF, binarized true glyph of the chosen identity for every arm",
                  verdict=("KILL_OUTER" if not all(passed.values()) else
                           "PASS_FOLD0_NEEDS_SECOND_FOLD" if FOLD == 0 else "PASS_CONFIRMATION_FOLD"),
                  wall_s=time.time() - T0)
    (OUT / "REPORT_fab01.json").write_text(json.dumps(report, indent=2))
    log(f"VERDICT {report['verdict']} {passed}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for stage in sys.argv[1:]:
        {"train": stage_train, "anchor": stage_anchor, "cnn": stage_cnn, "fuse": stage_fuse}[stage]()
