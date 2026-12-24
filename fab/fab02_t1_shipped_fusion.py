"""FAB-02. Task 1: EXP228 CNN evidence fused into the *shipped* decoder (Arm_B_iso, per-mouse tau).

Local Mac only, no submission. The base is the repo's own parity-checked loader for the live
Task 1 block logits (`scripts.run_exp149c_t1_shrink.load_fold`), decoded and scored exactly as
EXP149d did. One free parameter (alpha), selected on fold 0 and frozen for folds 4 and 5.

    python -B -m fab.fab02_t1_shipped_fusion inner
    FAB_FOLD=4 python -B -m fab.fab02_t1_shipped_fusion train cnn outer
    FAB_FOLD=5 python -B -m fab.fab02_t1_shipped_fusion train cnn outer
    FAB_FOLD=4 python -B -m fab.fab02_t1_shipped_fusion render      # FAB-02b, also fold 5
    python -B -m fab.fab02_t1_shipped_fusion verdict
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REQUIRED_ENV = dict(COPYFILE_DISABLE="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                    PYTORCH_ENABLE_MPS_FALLBACK="1", NO_SUBMIT="True", ALLOW_KAGGLE_SUBMIT="False")
for _k, _v in REQUIRED_ENV.items():
    assert os.environ.get(_k) == _v, f"run with {_k}={_v}"

FOLD = int(os.environ.get("FAB_FOLD", "4"))
OUT = Path("fab/runs/fab02_t1_shipped")
CKPT = Path("fab/runs") / f"cnn4_f{FOLD}"
F0 = Path("fab/runs/fab01_t1_fusion/f0")
MICE = ("mice1", "mice2")
SHIPPED_TAU = (0.16, 0.12)       # siclink/exp100_safe/public_t1.py
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
OUTER_FOLDS = (4, 5)
GATE = dict(delta=0.30, z=2.5, mouse=-0.15, control=0.10)
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|+{(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def rowz(x):
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-8)


def fuse(base, other, alpha):
    return base if alpha == 0 else base + alpha * rowz(other) * base.std(1, keepdims=True)


def shipped(fold):
    """Live Task 1 block logits, rows and columns in the cache's unseen-glyph order."""
    import scripts.run_exp149c_t1_shrink as c
    fd = c.load_fold(fold, "exp40_expected_utility" if fold == 0 else "exp44_unseen_utility")
    with np.load(f".cache_tmp/exp84_v3/cache_decode_f{fold}.npz") as z:
        unseen, msi = z["unseen"].astype(np.int64), z["msi"]
    assert [tuple(x) for x in msi.tolist()] == [(m, s) for m in range(2) for s in range(4)]
    assert [m for m, _ in fd["blocks"]] == [0] * 4 + [1] * 4 and len(np.unique(unseen)) == 340
    return c, fd, unseen


class Scorer:
    """Exact official OCF of the rendered glyph of the chosen identity; memo persisted per fold."""

    def __init__(self, c, fd, fold):
        from concurrent.futures import ProcessPoolExecutor
        self.c, self.fd, self.path = c, fd, OUT / f"memo_f{fold}.npy"
        self.memo = np.load(self.path) if self.path.exists() else np.full((340, 340), np.nan)
        self.pool = ProcessPoolExecutor(max_workers=4)

    def __call__(self, logits, mouse):
        picks = (self.c.posterior(logits, SHIPPED_TAU[mouse]) @ self.fd["U"].T).argmax(1)
        s = self.c.exact([picks], np.arange(340), self.fd["pix"], self.fd["imgs"], self.memo, self.pool)
        return np.asarray(s, float).ravel(), float((logits.argmax(1) == np.arange(340)).mean() * 100)

    def close(self):
        self.pool.shutdown(wait=True)
        np.save(self.path, self.memo)


# ───────────────────────── inner: fold 0 selects alpha ─────────────────────────
def stage_inner():
    c, fd, unseen = shipped(0)
    cnn = {}
    for mi, m in enumerate(MICE):
        z = np.load(F0 / f"cnn_{m}.npz")
        pos = {g: i for i, g in enumerate(z["outer_ids"].tolist())}
        col = np.array([pos[g] for g in unseen.tolist()])
        cnn[mi] = [z["outer"][s][col][:, col] for s in range(3)]
        archive = np.load("runs/exp79_font_raster/high_resolution/fold0.npz")
        raw = np.load(".cache_tmp/exp84_v3/cache_decode_f0.npz")["truth"]
        for s in range(3):      # cache blocks 0..2 are sessions 1..3, the sessions the fold-0 CNN was trained on
            np.testing.assert_array_equal(raw[mi * 4 + s], archive["truth"][mi * 3 + s])
    sc = Scorer(c, fd, 0)
    try:
        four = np.mean([np.mean([sc(L, m)[0].mean() for m, L in fd["blocks"] if m == mi]) for mi in range(2)])
        ref = json.loads(Path("runs/exp149d_t1_shrink_z/REPORT.json").read_text())["shipped_tau"]["f0"]["fold"]["base"]
        assert abs(four - ref) < 0.02, (four, ref)
        log(f"fold 0 shipped base, four blocks: {four:.3f} (EXP149d {ref:.3f})")
        table = {}
        for alpha in ALPHAS:
            per = {}
            for mi, m in enumerate(MICE):
                rows = [sc(fuse(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[mi][s], alpha), mi) for s in range(3)]
                per[m] = dict(ocf=float(np.mean([r[0].mean() for r in rows])), top1=float(np.mean([r[1] for r in rows])))
            per["mean"] = float(np.mean([per[m]["ocf"] for m in MICE]))
            table[alpha] = per
            log(f"inner alpha={alpha:<4} ocf={per['mean']:.3f} "
                + " ".join(f"{m}:{per[m]['ocf']:.2f}/top1 {per[m]['top1']:.1f}" for m in MICE))
    finally:
        sc.close()
    star = max(ALPHAS, key=lambda a: (table[a]["mean"], -a))
    gain = table[star]["mean"] - table[0.0]["mean"]
    (OUT / "inner.json").write_text(json.dumps(dict(
        fold=0, blocks="sessions 1-3 per mouse", tau=SHIPPED_TAU, table={str(a): v for a, v in table.items()},
        alpha_star=star, inner_gain=gain, base_four_blocks=float(four), verdict="KILL_INNER" if star == 0 else "GO_OUTER"),
        indent=2))
    log(f"alpha*={star} inner gain={gain:+.3f} -> {'KILL_INNER' if star == 0 else 'GO_OUTER'}")


# ───────────────────────── EXP228 CNN for a four-session fold ─────────────────────────
def frozen_alpha():
    inner = json.loads((OUT / "inner.json").read_text())
    assert inner["verdict"] == "GO_OUTER" and inner["alpha_star"] > 0
    return float(inner["alpha_star"])


def fold_data(m):
    """Z-scored trials (4 sessions, glyphs, 4 repeats, D); statistics from the training glyphs only."""
    import scripts.exp228_whitened_v1_cnn as E
    with np.load(f".cache_tmp/exp84_v3/cache_decode_f{FOLD}.npz") as z:
        unseen = z["unseen"].astype(np.int64)
    seen = np.setdiff1d(np.arange(2748), unseen)
    cal = np.sort(np.random.default_rng(22800).permutation(2408)[:340])
    train = np.setdiff1d(np.arange(2408), cal)
    assert len(seen) == 2408 and len(unseen) == 340 and len(train) == 2068
    raw = E.load_counts(m)
    assert raw.shape == (4, 2748, 4, E.UNITS[m] * E.BINS)

    def z(glyphs):
        ref = raw[:, seen[glyphs]]
        mu, sd = ref.mean((1, 2), keepdims=True), ref.std((1, 2), keepdims=True).clip(0.05)
        return ((raw[:, seen] - mu) / sd).astype(np.float32), ((raw[:, unseen] - mu) / sd).astype(np.float32)
    z_full, z_unseen = z(np.arange(2408))
    z_proxy, _ = z(train)
    return seen, unseen, train, cal, z_full, z_proxy, z_unseen


def encoder(m):
    import torch
    from torch import nn
    import scripts.exp228_whitened_v1_cnn as E

    class Encoder4(E.Encoder):
        """EXP228 encoder with the per-session readout sized for four training sessions."""

        def __init__(self, units, bins, sessions=4):
            super().__init__(units, bins)
            self.sessions = sessions
            self.dm = nn.Parameter(torch.zeros(sessions, units, 16, 16))
            self.dc = nn.Parameter(torch.zeros(sessions, units, 64, 3))
            self.gain = nn.Parameter(torch.ones(sessions, units, 1))
            self.bias = nn.Parameter(torch.zeros(sessions, units, bins))

        def read(self, features, shared=False):
            if shared:
                return super().read(features, shared=True)
            spatial = (self.mask + self.dm).flatten(2)
            projected = (features @ spatial.flatten(0, 1).T).transpose(1, 2)
            projected = projected.reshape(len(features), self.sessions, self.units, 64).transpose(0, 1)
            temporal = (projected.unsqueeze(-1) * (self.channel + self.dc)[:, None]).sum(-2) @ self.time
            return (temporal * self.gain[:, None] + self.bias[:, None]).flatten(2)

    net = Encoder4(E.UNITS[m], E.BINS).to(E.DEVICE)
    assert sum(p.numel() for p in net.parameters()) >= 300_000
    return net


def train_one(net, images, trials, idx, epochs, seed, tag):
    """EXP228 `train_model` / `whitened_mse_step` with the session count taken from the data."""
    import torch
    import scripts.exp228_whitened_v1_cnn as E
    path = CKPT / f"{tag}.pt"
    if path.exists():
        assert len(torch.load(path, map_location="cpu", weights_only=True)["losses"]) == epochs
        log(f"{tag} already trained")
        return
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, epochs=epochs, steps_per_epoch=math.ceil(len(idx) / E.BATCH))
    w = E.tensor(E.whitener(trials[:, idx].cpu().numpy()))
    S, _, R, _ = trials.shape
    assert (S, R) == (4, 4)
    days = torch.arange(S, device=E.DEVICE)[:, None]
    idx_t = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=E.DEVICE)
    losses = []
    for epoch in range(epochs):
        tick = time.monotonic()
        net.train()
        order = idx_t[torch.randperm(len(idx_t), device=E.DEVICE)]
        running = torch.zeros((), device=E.DEVICE)
        for start in range(0, len(order), E.BATCH):
            glyphs = order[start:start + E.BATCH]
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
        assert np.isfinite(losses[-1])
        if epoch == 0 or epoch + 1 == epochs or (epoch + 1) % 5 == 0:
            log(f"{tag} ep {epoch + 1}/{epochs} loss={losses[-1]:.5f} dt={time.monotonic() - tick:.2f}s")
    assert losses[-1] < losses[0], f"{tag} loss did not decrease"
    tmp = path.with_suffix(".partial.pt")
    torch.save(dict(model=net.state_dict(), losses=losses, epochs=epochs), tmp)
    tmp.replace(path)


def images_of(ids):
    import torch
    import scripts.exp228_whitened_v1_cnn as E
    sys.path.insert(0, "sources/participant_package_en")
    from src.dataloader import load_images
    pics = load_images(Path("data/official_dataset"))
    assert pics.shape == (2748, 64, 64) and pics.dtype == np.uint8
    return E.tensor(pics[:, None].astype(np.float32) / 255.0)[torch.as_tensor(ids, device=E.DEVICE)]


def stage_train():
    import torch
    import scripts.exp228_whitened_v1_cnn as E
    assert FOLD in OUTER_FOLDS and torch.backends.mps.is_available()
    assert (E.PROXY_EPOCHS, E.FULL_EPOCHS) == (10, 12)
    frozen_alpha()                                      # no training unless the inner stage said go
    CKPT.mkdir(parents=True, exist_ok=True)
    for m in MICE:
        seen, unseen, train, cal, z_full, z_proxy, _ = fold_data(m)
        images = images_of(seen)
        jobs = [("proxy", s, z_proxy, train, E.PROXY_EPOCHS) for s in E.PROXY_SEEDS]
        jobs += [("full", s, z_full, np.arange(2408), E.FULL_EPOCHS) for s in E.FULL_SEEDS]
        for kind, seed, trials, idx, epochs in jobs:
            torch.manual_seed(seed)
            net = encoder(m)
            train_one(net, images, E.tensor(trials), idx, epochs, seed, f"{m}-{kind}{seed}")
            del net
            torch.mps.empty_cache()


def rendered_unseen(unseen):
    """Binary 64x64 font renders of the unseen glyphs: the only images a Kaggle package has for them."""
    import scripts.exp228_whitened_v1_cnn as E
    from siclink.exp99_t1_cal.audit import hi_res
    pix = hi_res(np.load("runs/exp56_render_transfer/mapping.npz")["code"][unseen])
    assert pix.shape == (340, 64, 64) and set(np.unique(pix)) == {0, 255}
    return E.tensor(pix[:, None].astype(np.float32) / 255.0)


def stage_cnn(render=False):
    import torch
    import scripts.exp228_whitened_v1_cnn as E
    assert FOLD in OUTER_FOLDS
    for m in MICE:
        D = E.UNITS[m] * E.BINS
        seen, unseen, train, cal, z_full, z_proxy, z_unseen = fold_data(m)
        img_seen, img_unseen = images_of(seen), rendered_unseen(unseen) if render else images_of(unseen)

        def load(tag, epochs):
            state = torch.load(CKPT / f"{m}-{tag}.pt", map_location="cpu", weights_only=True)
            assert len(state["losses"]) == epochs
            net = encoder(m)
            net.load_state_dict(state["model"])
            return net
        # Proxy models never saw the 340 calibration glyphs; the fold's unseen glyphs are not used here.
        P = np.stack([E.predict(load(f"proxy{s}", E.PROXY_EPOCHS), img_seen[torch.as_tensor(cal, device=E.DEVICE)],
                                tta=True, shared=False) for s in E.PROXY_SEEDS])
        nets = [load(f"full{s}", E.FULL_EPOCHS) for s in E.FULL_SEEDS]
        mu_full = np.mean([E.predict(n, img_seen, tta=True, shared=False) for n in nets], 0)
        mu_unseen = np.mean([E.predict(n, img_unseen, tta=True, shared=False) for n in nets], 0)
        del nets
        torch.mps.empty_cache()
        assert P.shape == (2, 4, 340, D) and mu_full.shape == (4, 2408, D) and mu_unseen.shape == (4, 340, D)
        pred = np.concatenate([p.reshape(-1, D) for p in P for _ in range(4)])
        true = np.concatenate([z_proxy[:, cal, r].reshape(-1, D) for _ in P for r in range(4)])
        pack = E.fit_eigenpack(E.residual_cov(z_full), mu_full.reshape(-1, D), pred, true, n=1)
        pack["n"] = 4
        pack["V"] = np.einsum("dk,de,ek->k", pack["basis"], E.residual_cov(z_unseen), pack["basis"]).clip(0.02)
        ll = np.stack([E.ll_calibrated_eigen(z_unseen[s].mean(1), mu_unseen[s], pack) for s in range(4)])
        assert ll.shape == (4, 340, 340) and np.isfinite(ll).all()
        np.save(OUT / f"cnn{'_render' if render else ''}_f{FOLD}_{m}.npy", ll)
        log(f"CNN evidence{' (render input)' if render else ''} f{FOLD} {m}: kappa={pack['kappa']} "
            f"raw top1={[round(float((x.argmax(1) == np.arange(340)).mean() * 100), 1) for x in ll]}")


# ───────────────────────── outer: one read per fold at the frozen alpha ─────────────────────────
def stage_outer(render=False):
    from siclink.paired_gate import paired_sample_bootstrap_z
    assert FOLD in OUTER_FOLDS
    star = frozen_alpha()
    c, fd, unseen = shipped(FOLD)
    tag = "_render" if render else ""
    cnn = [np.load(OUT / f"cnn{tag}_f{FOLD}_{m}.npy") for m in MICE]
    shuffle = np.random.default_rng(22880).permutation(340)
    arms = {"SHIPPED": lambda b, e: b,
            "FUSED": lambda b, e: fuse(b, e, star),
            "CNN_ONLY": lambda b, e: rowz(e) * b.std(1, keepdims=True),
            "CONTROL_SHUFFLED_CNN": lambda b, e: fuse(b, e[:, shuffle], star)}
    sc = Scorer(c, fd, FOLD)
    scores, tops = {k: {} for k in arms}, {k: {} for k in arms}
    try:
        for name, build in arms.items():
            for mi, m in enumerate(MICE):
                rows = [sc(build(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[mi][s]), mi) for s in range(4)]
                scores[name][m], tops[name][m] = np.stack([r[0] for r in rows]), float(np.mean([r[1] for r in rows]))
    finally:
        sc.close()
    ref = json.loads(Path("runs/exp149d_t1_shrink_z/REPORT.json").read_text())["shipped_tau"][f"f{FOLD}"]["fold"]["base"]
    base = float(np.mean([scores["SHIPPED"][m].mean() for m in MICE]))
    assert abs(base - ref) < 0.02, (base, ref)          # same shipped base as EXP149d

    def glyph(name, mice=MICE):
        return np.mean([scores[name][m].mean(0) for m in mice], 0)
    rows = {}
    for name in arms:
        z = paired_sample_bootstrap_z(glyph(name), glyph("SHIPPED"), seed=228)
        per = {m: paired_sample_bootstrap_z(glyph(name, (m,)), glyph("SHIPPED", (m,)), seed=228) for m in MICE}
        rows[name] = dict(ocf={m: float(scores[name][m].mean()) for m in MICE},
                          ocf_mean=float(np.mean([scores[name][m].mean() for m in MICE])), top1=tops[name],
                          delta=z["delta_mean"], z=z["z"], ci95=z["ci95"],
                          delta_by_mouse={m: per[m]["delta_mean"] for m in MICE},
                          z_by_mouse={m: per[m]["z"] for m in MICE})
        log(f"f{FOLD} {name:<21} ocf {rows[name]['ocf']['mice1']:.3f}/{rows[name]['ocf']['mice2']:.3f}/"
            f"{rows[name]['ocf_mean']:.3f} top1 {tops[name]['mice1']:.1f}/{tops[name]['mice2']:.1f} "
            f"delta {z['delta_mean']:+.3f} z {z['z']:+.2f}")
    f, k = rows["FUSED"], rows["CONTROL_SHUFFLED_CNN"]
    passed = dict(delta=f["delta"] >= GATE["delta"], z=f["z"] >= GATE["z"],
                  mice=min(f["delta_by_mouse"].values()) >= GATE["mouse"], control=k["delta"] <= GATE["control"])
    (OUT / f"outer{tag}_f{FOLD}.json").write_text(json.dumps(dict(
        fold=FOLD, alpha=star, cnn_input_for_unseen_glyphs="binary font render" if render else "true image", tau=SHIPPED_TAU, shipped_base_exp149d=ref, arms=rows, passed=passed,
        fold_pass=bool(all(passed.values()))), indent=2))
    log(f"f{FOLD}{tag} pass={all(passed.values())} {passed}")


def stage_render():
    """FAB-02b: same checkpoints and alpha; the CNN sees font renders of the unseen glyphs."""
    stage_cnn(render=True)
    stage_outer(render=True)


def stage_r16():
    """R=16 read: the four session blocks of a mouse pooled (mean of per-block logits), one decode."""
    from siclink.paired_gate import paired_sample_bootstrap_z
    assert FOLD in OUTER_FOLDS
    star = frozen_alpha()
    c, fd, _ = shipped(FOLD)
    sc = Scorer(c, fd, FOLD)
    out = {}
    try:
        for tag in ("", "_render"):
            cnn = [np.load(OUT / f"cnn{tag}_f{FOLD}_{m}.npy") for m in MICE]
            for tau in (0.22, 0.08):
                rows = {}
                for name, alpha in (("SHIPPED", 0.0), ("FUSED", star)):
                    per = []
                    for mi in range(2):
                        pooled = np.mean([fuse(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[mi][s], alpha)
                                          for s in range(4)], 0)
                        picks = (c.posterior(pooled, tau) @ fd["U"].T).argmax(1)
                        per.append(np.asarray(c.exact([picks], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool),
                                              float).ravel())
                    rows[name] = np.stack(per)
                z = paired_sample_bootstrap_z(rows["FUSED"].mean(0), rows["SHIPPED"].mean(0), seed=228)
                key = f"tau{tau}_cnn_input_{'render' if tag else 'true_image'}"
                out[key] = dict(shipped=float(rows["SHIPPED"].mean()), fused=float(rows["FUSED"].mean()),
                                shipped_by_mouse=rows["SHIPPED"].mean(1).tolist(), fused_by_mouse=rows["FUSED"].mean(1).tolist(),
                                delta=z["delta_mean"], z=z["z"])
                log(f"f{FOLD} R16 {key}: shipped {out[key]['shipped']:.3f} fused {out[key]['fused']:.3f} "
                    f"delta {z['delta_mean']:+.3f} z {z['z']:+.2f}")
    finally:
        sc.close()
    (OUT / f"r16_f{FOLD}.json").write_text(json.dumps(dict(fold=FOLD, alpha=star, pooled="4 sessions per mouse", reads=out), indent=2))


def stage_verdict():
    inner = json.loads((OUT / "inner.json").read_text())
    outer = {f: json.loads((OUT / f"outer_f{f}.json").read_text()) for f in OUTER_FOLDS} if inner["verdict"] == "GO_OUTER" else {}
    verdict = inner["verdict"] if not outer else "PASS_BOTH_FOLDS" if all(o["fold_pass"] for o in outer.values()) else "KILL_OUTER"
    (OUT / "REPORT_fab02.json").write_text(json.dumps(dict(
        experiment="FAB02_T1_SHIPPED_DECODER_PLUS_EXP228_CNN", NO_SUBMIT=True, ALLOW_KAGGLE_SUBMIT=False,
        gate=GATE, alphas=list(ALPHAS), inner=inner, outer={f"f{f}": o for f, o in outer.items()}, verdict=verdict,
        scoring="official exact OCF, rendered glyph of the chosen identity vs true image (audit.exact)"), indent=2))
    log(f"VERDICT {verdict}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for stage in sys.argv[1:]:
        {"inner": stage_inner, "train": stage_train, "cnn": stage_cnn, "outer": stage_outer,
         "render": stage_render, "r16": stage_r16, "verdict": stage_verdict}[stage]()
