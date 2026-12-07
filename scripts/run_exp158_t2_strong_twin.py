"""EXP158 — stronger forward twin for T2 synthetic-day ID (Codex-locked, fold 1 first).

Consult: .cache_tmp/exp158_consult/answer.md (gpt-6.2-sol high).

Locked recipe (do not retune on outer):
  Twin: ForwardV1Real trunk + per-unit 128-d gain; RF centers ~U[-0.45,0.45]^2; σ0=0.25;
        100 ep, bs 32, AdamW 1e-3, wd 1e-4, cosine → 1e-5; MSE on 4-rep Anscombe mean;
        per-day glyph-center, pooled within-day SD (floor 0.05).
  Synthetic: one deterministic day = average of the two denormalized twin day-preds (recenter,
             floor at 2√(3/8)); NO residual. Identifier always sees exactly 2 real days
             (+ optional syn). Outer averages 3 donor-pair identifier matrices (row-z).
  Grid: shipped (k=0,α=0) + k∈{0,1}×α∈{0.05,0.10}. Advance only if winner has k=1 and
        inner mean gain ≥ +0.10. Ties → lower k, then lower α.
  Fold: FOLD=1 first (held session3; locks γ1=0.35, γ2=1.0, τ=0.17). New outer vs EXP157.
  PASS: mean≥+0.30, each mouse≥−0.15, paired z≥2.5.

Usage: FOLD=1 python scripts/run_exp158_t2_strong_twin.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Worker path must stay light: parse argv before heavy imports.
_IS_WORKER = "--worker" in sys.argv

G = 2408
SEED = 158
EPOCHS = 100
BATCH = 32
LR, WD, ETA_MIN = 1e-3, 1e-4, 1e-5
SD_FLOOR = 0.05
ANS_FLOOR = float(2.0 * np.sqrt(0.375))
HEARTBEAT_SEC = 300


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e158] {msg}", flush=True)


class StrongForwardV1(nn.Module):
    """ForwardV1Real trunk + Codex RF prior + per-unit 128-channel gain."""

    def __init__(self, n_units, n_sess, t_bins, width=64, seed=SEED):
        super().__init__()
        from scripts.solo_real_forward_v1 import ResBlock

        self.n_units, self.t_bins, self.n_sess = n_units, t_bins, n_sess
        self.stem = nn.Sequential(nn.Conv2d(13, width, 3, padding=1), nn.GELU())
        self.s1 = ResBlock(width, width)
        self.d1 = ResBlock(width, width * 2, stride=2)
        self.s2 = ResBlock(width * 2, width * 2)
        self.d2 = ResBlock(width * 2, width * 2, stride=2)
        self.s3 = ResBlock(width * 2, 128)
        self.xy = nn.Parameter(torch.zeros(n_units, 2))
        self.log_sig = nn.Parameter(torch.zeros(n_units))
        self.temp = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, t_bins))
        self.sess_g = nn.Embedding(n_sess, n_units)
        self.sess_b = nn.Embedding(n_sess, n_units)
        nn.init.ones_(self.sess_g.weight)
        nn.init.zeros_(self.sess_b.weight)
        self.unit_gain = nn.Parameter(torch.ones(n_units, 128))
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            self.xy.copy_(torch.from_numpy(rng.uniform(-0.45, 0.45, size=(n_units, 2)).astype(np.float32)))
            self.log_sig.fill_(float(np.log(np.expm1(0.20))))  # softplus+0.05 ≈ 0.25

    def encode_base(self, x13):
        h = self.s3(self.d2(self.s2(self.d1(self.s1(self.stem(x13))))))
        b, _, hh, ww = h.shape
        yy = torch.linspace(-1, 1, hh, device=h.device).view(1, 1, hh, 1).expand(b, 1, hh, ww)
        xx = torch.linspace(-1, 1, ww, device=h.device).view(1, 1, 1, ww).expand(b, 1, hh, ww)
        grid = torch.cat([yy, xx], 1)
        mu, sig = torch.tanh(self.xy), F.softplus(self.log_sig).view(1, -1, 1, 1) + 0.05
        d2 = (grid[:, None, 0] - mu[None, :, 0, None, None]) ** 2 + (
            grid[:, None, 1] - mu[None, :, 1, None, None]
        ) ** 2
        w = torch.exp(-0.5 * d2 / (sig ** 2))
        w = w / w.sum((-2, -1), keepdim=True).clamp_min(1e-6)
        feat = (h[:, None] * w[:, :, None]).sum((-2, -1))
        return self.temp(feat * self.unit_gain[None])

    def apply_session(self, h_base, sess):
        return h_base * self.sess_g(sess)[:, :, None] + self.sess_b(sess)[:, :, None]


def normalize_days(Y_days):
    mu = Y_days.mean(0)
    sds = [Y_days[:, d].std(0) for d in range(Y_days.shape[1])]
    sd = np.maximum(np.mean(np.stack(sds, 0), 0), SD_FLOOR).astype(np.float32)
    Yn = ((Y_days - mu[None]) / sd[None]).astype(np.float32)
    return Yn, mu.astype(np.float32), sd


def denorm_pred(pred_n, mu_d, sd):
    out = pred_n * sd[None] + mu_d[None]
    out = out - out.mean(0, keepdims=True)
    return np.maximum(out, ANS_FLOOR).astype(np.float32)


def synthetic_from_preds(preds_n, mus, sd):
    dens = [denorm_pred(preds_n[d], mus[d], sd) for d in range(len(preds_n))]
    return np.maximum(np.mean(np.stack(dens, 0), 0), ANS_FLOOR).astype(np.float32)


def _train_loop(Y_days, g13, device, seed, ckpt_path, hb_path, start_ep=0, state=None):
    torch.manual_seed(seed)
    _, D, U, T = Y_days.shape
    Yn, mu, sd = normalize_days(Y_days)
    Yn_t = torch.from_numpy(Yn)
    Xg = torch.from_numpy(g13.astype(np.float32))
    model = StrongForwardV1(n_units=U, n_sess=D, t_bins=T, seed=seed).to(device)
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert nparam >= 300_000, nparam
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=ETA_MIN)
    losses = []
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        losses = list(state.get("losses", []))
        mu = np.asarray(state["mu"], np.float32)
        sd = np.asarray(state["sd"], np.float32)
    for ep in range(start_ep, EPOCHS):
        model.train()
        order = torch.randperm(G)
        tot, n = 0.0, 0
        for s in range(0, G, BATCH):
            idx = order[s:s + BATCH]
            xb = Xg[idx].to(device)
            yb = Yn_t[idx].to(device)
            h = model.encode_base(xb)
            loss = 0.0
            for d in range(D):
                sess = torch.full((len(idx),), d, device=device, dtype=torch.long)
                loss = loss + F.mse_loss(model.apply_session(h, sess), yb[:, d])
            loss = loss / D
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
            n += len(idx)
        sched.step()
        ep_loss = tot / max(n, 1)
        losses.append(ep_loss)
        torch.save(
            {
                "epoch": ep + 1,
                "loss": ep_loss,
                "losses": losses,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "nparam": nparam,
                "mu": mu,
                "sd": sd,
            },
            ckpt_path,
        )
        hb_path.write_text(json.dumps({"epoch": ep + 1, "loss": ep_loss, "t": time.time()}))
        if (ep + 1) % 10 == 0 or ep == 0:
            log(f"      ep {ep+1}/{EPOCHS} loss={ep_loss:.4f} device={device}")
    assert np.isfinite(losses[0]) and np.isfinite(losses[-1])
    assert losses[-1] < losses[0], (losses[0], losses[-1])
    return nparam, losses, mu, sd


def _predict_from_ckpt(st, g13, shape, device):
    _G, D, U, T = shape
    model = StrongForwardV1(n_units=U, n_sess=D, t_bins=T, seed=SEED).to(device)
    model.load_state_dict(st["model"])
    model.eval()
    Xg = torch.from_numpy(g13.astype(np.float32))
    preds = []
    with torch.no_grad():
        for d in range(D):
            outs = []
            for s in range(0, _G, BATCH):
                xb = Xg[s:s + BATCH].to(device)
                h = model.encode_base(xb)
                sess = torch.full((len(xb),), d, device=device, dtype=torch.long)
                outs.append(model.apply_session(h, sess).cpu().numpy())
            preds.append(np.concatenate(outs, 0))
    return preds


def worker_main(args):
    Y = np.load(args.y)
    g13 = np.load(args.g13)
    device = torch.device(args.device if not (args.device == "mps" and not torch.backends.mps.is_available()) else "cpu")
    state = None
    start = int(args.start_ep)
    if args.ckpt.exists() and start > 0:
        state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    _train_loop(Y, g13, device, args.seed, args.ckpt, args.hb, start_ep=start, state=state)
    return 0


def train_twin_supervised(Y_days, g13, tag, out_dir, seed=SEED):
    ckpt_dir = out_dir / "twin_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / f"{tag}.pt"
    hb = ckpt_dir / f"{tag}.hb.json"
    ypath = ckpt_dir / f"{tag}_Y.npy"
    gpath = ckpt_dir / f"{tag}_g13.npy"
    if not ypath.exists() or not np.array_equal(np.load(ypath, mmap_mode="r").shape, Y_days.shape):
        np.save(ypath, Y_days)
    if not gpath.exists() or np.load(gpath, mmap_mode="r").shape != g13.shape:
        np.save(gpath, g13)

    device_order = [os.environ["FORCE_DEVICE"]] if os.environ.get("FORCE_DEVICE") else (
        ["mps", "cpu"] if torch.backends.mps.is_available() else ["cpu"]
    )

    for device in device_order:
        start_ep = 0
        if ckpt.exists():
            try:
                st = torch.load(ckpt, map_location="cpu", weights_only=False)
                start_ep = int(st.get("epoch", 0))
                if start_ep >= EPOCHS and st["losses"][-1] < st["losses"][0]:
                    log(f"    twin {tag}: reuse ckpt ep={start_ep}")
                    preds = _predict_from_ckpt(st, g13, Y_days.shape, "cpu")
                    syn = synthetic_from_preds(preds, st["mu"], st["sd"])
                    return syn, dict(nparam=st["nparam"], losses=st["losses"], device=device, tag=tag)
            except Exception as exc:
                log(f"    twin {tag}: ckpt load failed ({exc}); restart")
                start_ep = 0

        cmd = [
            sys.executable, str(Path(__file__).resolve()), "--worker",
            "--tag", tag, "--device", device, "--seed", str(seed),
            "--y", str(ypath), "--g13", str(gpath), "--ckpt", str(ckpt), "--hb", str(hb),
            "--start-ep", str(start_ep),
        ]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        log(f"    twin {tag}: launch worker device={device} start_ep={start_ep}")
        if hb.exists():
            hb.unlink()
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
        last_hb = time.time()
        while proc.poll() is None:
            time.sleep(5)
            if hb.exists():
                try:
                    last_hb = float(json.loads(hb.read_text()).get("t", last_hb))
                except Exception:
                    pass
            if time.time() - last_hb > HEARTBEAT_SEC:
                log(f"    twin {tag}: heartbeat timeout on {device}; killing")
                proc.kill()
                try:
                    proc.wait(timeout=30)
                except Exception:
                    pass
                break
        if proc.poll() == 0 and ckpt.exists():
            st = torch.load(ckpt, map_location="cpu", weights_only=False)
            if int(st.get("epoch", 0)) >= EPOCHS:
                preds = _predict_from_ckpt(st, g13, Y_days.shape, "cpu")
                syn = synthetic_from_preds(preds, st["mu"], st["sd"])
                log(f"    twin {tag}: done loss {st['losses'][0]:.4f}->{st['losses'][-1]:.4f} params={st['nparam']}")
                return syn, dict(nparam=st["nparam"], losses=st["losses"], device=device, tag=tag)
        log(f"    twin {tag}: incomplete on {device} rc={proc.poll()}")
    raise RuntimeError(f"twin {tag} failed on all devices")


def main():
    os.environ.setdefault("FOLD", "1")
    FOLD = int(os.environ.get("FOLD", "1"))
    assert FOLD == 1, "EXP158 first outer is fold 1 (Codex lock); refuse other folds in this script"

    from scripts.exp32_expected_ocf import posterior
    from scripts.exp32_gaussian import add_evidence
    from scripts.run_exp122b_lda_fusion import fuse_np
    from scripts.run_exp151_t2_ridge_identifier import build, fuse_t
    from scripts.run_exp155_t2_whitened_gauss import whitened_gauss_scores
    from scripts.solo_real_forward_v1 import DEVICE, build_glyph13
    from siclink.exp121_core.common import MICE, RUNS, exact_png, fold_ctx, load_train
    from siclink.paired_gate import paired_sample_bootstrap_z

    TAU_ANCHOR = 0.17
    ALPHAS = (0.05, 0.10)
    K_OPTS = (0, 1)
    INNER_ADVANCE = 0.10
    PASS_MEAN, PASS_FLOOR, PASS_Z = 0.30, -0.15, 2.5
    CACHE = ROOT / ".cache_tmp" / "exp122b_lda_fusion" / f"f{FOLD}"
    OUT = RUNS / "exp158_t2_strong_twin" / f"f{FOLD}"
    CONSULT = ROOT / ".cache_tmp" / "exp158_consult" / "answer.md"
    _LOCK = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())["inner_lock"]
    TAU_SHIP = float(_LOCK["tau_star"])
    G1 = float(_LOCK["gamma_star"])
    G2 = float(_LOCK["gamma2_star"])

    def decode(L, tau, U2):
        return (posterior(L.astype(np.float32), tau) @ U2.T).argmax(1)

    def zrow(R):
        R = R.astype(np.float64)
        return ((R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-8)).astype(np.float32)

    def anscombe_mean(X):
        return (2.0 * np.sqrt(X.astype(np.float32) + 0.375)).mean(1)

    def pair_identifier(Y_map, fit_pair, query_idx, syn_or_none):
        fit = [Y_map[a].reshape(G, -1) for a in fit_pair]
        if syn_or_none is not None:
            fit.append(syn_or_none.reshape(G, -1))
        return whitened_gauss_scores(fit, Y_map[query_idx].reshape(G, -1))

    assert CONSULT.exists(), "missing Codex consult"
    assert abs(G1 - 0.35) < 1e-9 and abs(G2 - 1.0) < 1e-9 and abs(TAU_SHIP - 0.17) < 1e-9

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    C = build()
    ids, pix, memo, U2 = C["ids"], C["pix"], C["memo"], C["U2"]
    ctx = fold_ctx(FOLD)
    sessions = [*ctx["train_sessions"], ctx["heldout_session"]]
    log(f"fold={FOLD} held={ctx['heldout_session']} lock tau={TAU_SHIP} g1={G1} g2={G2}")
    log(f"consult={CONSULT}")

    rawY = {m: [] for m in MICE}
    for m in MICE:
        for s in sessions:
            X, _B = load_train(m, s)
            rawY[m].append(anscombe_mean(X[ids]))

    g13 = np.asarray(build_glyph13(np.asarray(pix[ids]), DEVICE), dtype=np.float32)
    log(f"glyph13 {g13.shape}")

    for m in MICE:
        Lship_o = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        ref = np.load(CACHE / f"pred_T2_1_boosted_lda_{m}.npy")
        ref_a = np.load(CACHE / f"pred_T2_1_anchor_alpha0_{m}.npy")
        mism = int((decode(Lship_o, TAU_SHIP, U2) != ref).sum())
        mism_a = int((decode(C["LB"][m], TAU_ANCHOR, U2) != ref_a).sum())
        log(f"preflight {m}: shipped mismatches {mism}, anchor mismatches {mism_a}")
        assert mism == 0 and mism_a == 0

    cells = {}
    twin_meta = {}
    for m in MICE:
        Y = {a: rawY[m][a] for a in range(4)}
        for v in range(3):
            fit = [a for a in range(3) if a != v]
            tag = f"inner_{m}_fit{fit[0]}{fit[1]}_q{v}"
            Y_days = np.stack([Y[a] for a in fit], 1)
            syn, meta = train_twin_supervised(
                Y_days, g13, tag, OUT, seed=SEED + v + (0 if m == "mice1" else 10)
            )
            twin_meta[tag] = dict(
                nparam=meta["nparam"], device=meta["device"],
                loss0=meta["losses"][0], lossN=meta["losses"][-1],
            )
            R0 = pair_identifier(Y, fit, v, None)
            R1 = pair_identifier(Y, fit, v, syn)
            Lship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            Lb = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            cells[(m, v)] = dict(Lship=Lship, Lb=Lb, R={0: R0, 1: R1})
            log(f"inner {m} v{v}: twin loss {meta['losses'][0]:.4f}->{meta['losses'][-1]:.4f}")

    base = {
        key: float(exact_png(ids[decode(c["Lship"], TAU_SHIP, U2)], ids, pix, memo).mean())
        for key, c in cells.items()
    }

    settings = [("shipped", 0, 0.0)] + [(f"k{k}", k, a) for k in K_OPTS for a in ALPHAS]
    inner = {}
    for name, k, a in settings:
        gains = []
        for key, c in cells.items():
            L = c["Lship"] if name == "shipped" else c["Lship"] + a * add_evidence(c["Lb"], c["R"][k], None)
            s = float(exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo).mean())
            gains.append(s - base[key])
        inner[name] = dict(k=k, alpha=a, mean_gain=float(np.mean(gains)), cell_gains=gains)
        log(f"setting {name}: mean inner gain {inner[name]['mean_gain']:+.4f}")

    def rank_key(nm):
        d = inner[nm]
        return (round(d["mean_gain"], 9), -d["k"], -d["alpha"])

    best_name = max(inner, key=rank_key)
    best = inner[best_name]
    lock = {
        "setting": best_name,
        "k": best["k"],
        "alpha": best["alpha"],
        "inner_mean_gain": best["mean_gain"],
        "inner_all": {n: inner[n]["mean_gain"] for n in inner},
        "fold": FOLD,
        "heldout": ctx["heldout_session"],
        "lock": {"tau": TAU_SHIP, "g1": G1, "g2": G2},
        "consult": str(CONSULT),
        "ALLOW_KAGGLE_SUBMIT": False,
        "twin_meta": twin_meta,
    }
    (OUT / "SELECTION_LOCK.json").write_text(json.dumps(lock, indent=2, default=float))
    log(f"LOCKED {best_name} gain={best['mean_gain']:+.4f}")

    report = dict(lock)
    advance = bool(best["k"] == 1 and best["mean_gain"] >= INNER_ADVANCE)
    if not advance:
        report["verdict"] = "KILL_INNER_NO_ADVANCE"
        report["reason"] = "need k=1 and inner_mean_gain>=+0.10"
        report["wall_s"] = time.time() - t0
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        log(f"stop before outer: {report['verdict']}")
        return report

    k_star, a_star = best["k"], best["alpha"]
    per, sel_s, ship_s = {}, [], []
    for m in MICE:
        Y = {i: rawY[m][i] for i in range(4)}
        Rs = []
        for i, pair in enumerate(((0, 1), (0, 2), (1, 2))):
            tag = f"outer_{m}_pair{pair[0]}{pair[1]}"
            Y_days = np.stack([Y[p] for p in pair], 1)
            syn, meta = train_twin_supervised(
                Y_days, g13, tag, OUT, seed=SEED + 100 + i + (0 if m == "mice1" else 20)
            )
            twin_meta[tag] = dict(
                nparam=meta["nparam"], device=meta["device"],
                loss0=meta["losses"][0], lossN=meta["losses"][-1],
            )
            R = pair_identifier(Y, list(pair), 3, syn if k_star == 1 else None)
            Rs.append(zrow(R))
        R_o = np.mean(np.stack(Rs, 0), 0).astype(np.float32)
        Lship_o = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        L = Lship_o + a_star * add_evidence(C["LB"][m].astype(np.float32), R_o, None)
        s_ship = exact_png(ids[decode(Lship_o, TAU_SHIP, U2)], ids, pix, memo)
        s_sel = exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo)
        per[m] = dict(ocf_ship=float(s_ship.mean()), ocf_sel=float(s_sel.mean()), gain=float((s_sel - s_ship).mean()))
        sel_s.append(np.asarray(s_sel, np.float64))
        ship_s.append(np.asarray(s_ship, np.float64))
        log(f"outer {m}: shipped {s_ship.mean():.4f} selected {s_sel.mean():.4f} gain {per[m]['gain']:+.4f}")

    gains = [per[m]["gain"] for m in MICE]
    mean_gain = float(np.mean(gains))
    zstat = paired_sample_bootstrap_z(np.concatenate(sel_s), np.concatenate(ship_s))
    passed = bool(mean_gain >= PASS_MEAN and min(gains) >= PASS_FLOOR and zstat["z"] >= PASS_Z)
    report.update(
        outer=dict(setting=best_name, per_mouse=per, mean_gain=mean_gain, paired_bootstrap=zstat),
        twin_meta=twin_meta,
        verdict="PASS_TO_CONFIRM" if passed else "KILL_OUTER",
        wall_s=time.time() - t0,
    )
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(json.dumps({"verdict": report["verdict"], "setting": best_name, "mean_gain": mean_gain, "z": zstat["z"]}, default=float))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--tag")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--y", type=Path)
    parser.add_argument("--g13", type=Path)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--hb", type=Path)
    parser.add_argument("--start-ep", type=int, default=0)
    args, _ = parser.parse_known_args()
    if args.worker:
        sys.exit(worker_main(args) or 0)
    main()
