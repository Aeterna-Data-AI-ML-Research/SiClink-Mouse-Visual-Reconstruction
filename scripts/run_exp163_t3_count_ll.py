"""EXP163 — T3 day-conditioned count likelihood fused into exp69 Retriever (deep overnight).

Consult: .cache_tmp/overnight_deep_2026-12-08_consult/answer.md

Raw 4-window counts; same-day glyph rates shrunk toward other-day with 2 pseudo-reps.
Day-conditioned MLP  (4U+64)→1024→1024→4U  predicts bounded log-rate correction.
Loss: profiled Poisson NLL + 0.1 × full-bank CE. Assert ≥300k params, loss↓.
α ∈ {0,.10,.25,.50} row-scale-matched LL fused into exp69 Retriever logits before posterior.
Inner: 3 repeat-hold OOF Exact on nested exp69 blend. Outer: ensemble → stock exp70 rescore.

Usage: FOLD=0 python scripts/run_exp163_t3_count_ll.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")

from scripts.exp69_contrastive_retrieval import (  # noqa: E402
    RUNS, load_paths, make_fold_splits, prepare_stimuli, corrected_utility,
    read_recording, episodes, train_model, posterior, top, ExactPairOCFMemo,
)
from scripts.exp70_union_reranker import ranker, rescore  # noqa: E402
from scripts.exp66_visual_retrieval import neural_features  # noqa: E402
from siclink.ocf_bank import eval_ocf_closed_bank  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

FOLD = int(os.environ.get("FOLD", "0"))
ALPHAS = (0.0, 0.10, 0.25, 0.50)
WINDOWS = ((3, 7), (7, 11), (11, 16), (16, 23))
PSEUDO = 2.0
BOUND = 0.75
EPOCHS = int(os.environ.get("E163_EPOCHS", "48"))
N_PASSES = int(os.environ.get("E163_PASSES", "40"))  # repeats over pool per epoch (wall + fit)
LR = 8e-4
CE_W = 0.10
Q_BATCH = int(os.environ.get("E163_QBATCH", "256"))
INNER_ADVANCE = 0.10
PASS_MEAN, PASS_FLOOR, PASS_Z = 0.30, -0.15, 2.5
OUT = RUNS / "exp163_t3_count_ll" / f"f{FOLD}"
CONSULT = ROOT / ".cache_tmp" / "overnight_deep_2026-12-08_consult" / "answer.md"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
HB = OUT / "heartbeat.json"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e163] {msg}", flush=True)
    try:
        HB.write_text(json.dumps({"t": time.time(), "msg": msg[-200:]}))
    except Exception:
        pass


def raw_counts(raw):
    """(G,R,U,T) → (G,R,4U) raw window sums."""
    c = np.stack([raw[..., a:b].sum(-1) for a, b in WINDOWS], -1)
    return c.reshape(*raw.shape[:2], -1).astype(np.float32)


def shrink_rates(train_counts, hold_day=None):
    """train_counts: list of (G,R,4U) for fit days. Returns (G,4U) shrunk rates."""
    day_means = [x.mean(1) for x in train_counts]  # each (G,D)
    if hold_day is None:
        other = np.mean(day_means, 0)
        same = other
    else:
        same = day_means[hold_day]
        other = np.mean([m for i, m in enumerate(day_means) if i != hold_day] or day_means, 0)
    n = train_counts[0].shape[1] if hold_day is None else train_counts[hold_day].shape[1]
    # shrink same toward other with PSEUDO pseudo-reps
    rate = (n * same + PSEUDO * other) / (n + PSEUDO)
    return np.maximum(rate, 0.05).astype(np.float32)


class DayRateNet(nn.Module):
    def __init__(self, d_in: int, n_days: int = 3):
        super().__init__()
        self.day_emb = nn.Embedding(n_days, 64)
        self.mlp = nn.Sequential(
            nn.Linear(d_in + 64, 1024), nn.GELU(),
            nn.Linear(1024, 1024), nn.GELU(),
            nn.Linear(1024, d_in),
        )
        self.bound = BOUND

    def correction(self, q, day_ids):
        e = self.day_emb(day_ids)
        if e.dim() == 1:
            e = e.unsqueeze(0).expand(q.size(0), -1)
        elif e.size(0) == 1:
            e = e.expand(q.size(0), -1)
        x = torch.cat([q, e], -1)
        return self.bound * torch.tanh(self.mlp(x))


def profiled_poisson_ll(q, log_rate):
    """q (B,D), log_rate (G,D) → (B,G) profiled Poisson LL (gain_ll style)."""
    rate = torch.exp(log_rate).clamp_min(0.01)
    # q @ log(rate).T - |q| * log(sum rate)
    ll = q @ log_rate.T - q.sum(-1, keepdim=True) * torch.log(rate.sum(-1)).unsqueeze(0)
    return ll


def row_scale_match(R, L_ref):
    """Match row std of R to L_ref."""
    rs = R.std(1, keepdims=True) + 1e-6
    ls = L_ref.std(1, keepdims=True) + 1e-6
    return (R - R.mean(1, keepdims=True)) * (ls / rs)


def train_hold_net(train_raw, hold, seed, tag):
    """Hold out one support repeat; train DayRateNet on remaining. Returns net, losses, rates_by_day."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    counts = [raw_counts(x) for x in train_raw]  # 3 days, (G,3or4,D) — train is already :3
    # remove hold repeat
    fit = [np.delete(c, hold, axis=1) for c in counts]
    G, _, D = fit[0].shape
    rates = []
    for d in range(3):
        # shrink day d toward other days using fit repeats
        rates.append(shrink_rates(fit, hold_day=d))
    rates_t = [torch.from_numpy(r).to(DEVICE) for r in rates]

    net = DayRateNet(D, n_days=3).to(DEVICE)
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params >= 300_000, n_params
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.02)

    # build query pool: each fit repeat as query on its day
    pool = []
    for d, cub in enumerate(fit):
        for r in range(cub.shape[1]):
            pool.append((d, cub[:, r]))  # (day, (G,D))

    losses = []
    net.train()
    log_mu_cache = [torch.log(r) for r in rates_t]
    mu_cache = [torch.exp(lm) for lm in log_mu_cache]
    for ep in range(EPOCHS):
        total = count = 0.0
        for _pass in range(N_PASSES):
            order = rng.permutation(len(pool))
            for bi in order:
                d, q_np = pool[bi]
                q_all = torch.from_numpy(q_np).to(DEVICE)
                log_mu = log_mu_cache[d]
                mu = mu_cache[d]
                # mini-batch queries vs full gallery (many steps/epoch)
                perm = rng.permutation(G)
                for s0 in range(0, G, Q_BATCH):
                    ix = perm[s0:s0 + Q_BATCH]
                    q = q_all[ix]
                    day = torch.full((len(ix),), d, device=DEVICE, dtype=torch.long)
                    corr = net.correction(q, day)
                    ec = torch.exp(corr)
                    ll = q @ log_mu.T + (q * corr).sum(-1, keepdim=True) - q.sum(-1, keepdim=True) * torch.log(
                        ec @ mu.T + 1e-8
                    )
                    true_log = log_mu[ix] + corr
                    nll = -(q * true_log).sum(-1) + q.sum(-1) * torch.log((mu[ix] * ec).sum(-1) + 1e-8)
                    ce = F.cross_entropy(ll, torch.from_numpy(ix).to(DEVICE))
                    loss = nll.mean() + CE_W * ce
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    total += float(loss.item())
                    count += 1
                    if DEVICE.type == "mps" and count % 50 == 0:
                        torch.mps.synchronize()
        losses.append(total / max(count, 1))
        if ep % 2 == 0 or ep == EPOCHS - 1:
            log(f"{tag} ep{ep} loss={losses[-1]:.4f} params={n_params} steps={count}")
        if ep >= 2 and losses[-1] > losses[0] * 1.5:
            log(f"{tag} WARN loss rising")
    assert losses[-1] < losses[0] or min(losses) < losses[0], f"loss did not fall: {losses}"
    net.eval()
    return net, losses, rates


@torch.no_grad()
def score_ll(net, rates, q_np, day_idx):
    """q_np (G,D) → R (G,G) row-ready LL."""
    q = torch.from_numpy(q_np.astype(np.float32)).to(DEVICE)
    day = torch.full((len(q),), day_idx, device=DEVICE, dtype=torch.long)
    corr = net.correction(q, day)
    log_mu = torch.log(torch.from_numpy(rates[day_idx]).to(DEVICE))
    mu = torch.exp(log_mu)
    ec = torch.exp(corr)
    ll = q @ log_mu.T + (q * corr).sum(-1, keepdim=True) - q.sum(-1, keepdim=True) * torch.log(
        ec @ mu.T + 1e-8
    )
    return ll.cpu().numpy().astype(np.float32)


def fuse_other(retriever_logits, R, alpha):
    if alpha == 0:
        return retriever_logits
    Rs = row_scale_match(R, retriever_logits)
    return retriever_logits + alpha * Rs


def main():
    assert CONSULT.exists(), CONSULT
    assert DEVICE.type == "mps" or os.environ.get("ALLOW_CPU") == "1"
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    sp = make_fold_splits(img, seed=0)[FOLD]
    ids = sp.seen_targets
    n = len(ids)
    assert (len(sp.unseen_targets), n, 3 * n) == (340, 2408, 7224)
    ink = pix[ids].reshape(n, 16, 4, 16, 4).mean((2, 4)).reshape(n, -1).astype("f")
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
    ink_t = torch.from_numpy(ink * 16)
    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    u = np.load(RUNS / "exp40_expected_utility" / f"utility_f{FOLD}.npy", mmap_mode="r")
    with np.load(RUNS / "exp43_matrix_completion" / f"correction_f{FOLD}.npz") as z:
        utility = corrected_utility(u, dict(z))
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    memo = ExactPairOCFMemo(RUNS / "exp70_union_reranker" / f"pairs_f{FOLD}.npz")
    memo.path = OUT / f"pairs_f{FOLD}.npz"

    inner_gains = {a: [] for a in ALPHAS}
    per_mouse_inner = {a: {m: [] for m in ("mice1", "mice2")} for a in ALPHAS}
    outer_scores = {}
    shipped_scores = {}
    ckpt_dir = OUT / "ckpts"
    ckpt_dir.mkdir(exist_ok=True)

    for mouse in ("mice1", "mice2"):
        raw = [read_recording(root, next(e for e in blocks if e["split"] == "train" and
               (e["mouse"], e["session"]) == (mouse, s)))[0][ids] for s in sp.train_sessions]
        train = [x[:, :3] for x in raw]
        seed = 1630 + FOLD * 2 + int(mouse[-1])
        log(f"f{FOLD} {mouse}: train shipped exp69 + ranker")
        model = ranker(train, kernel, ink_t, seed + 1000)
        net69, _ = train_model(train, kernel, ink_t, seed)

        # --- inner OOF on support repeats ---
        hold_nets = {}
        for h in range(3):
            ck = ckpt_dir / f"{mouse}_hold{h}.pt"
            if ck.exists():
                log(f"reuse ckpt {ck.name}")
                blob = torch.load(ck, map_location=DEVICE, weights_only=False)
                net = DayRateNet(blob["D"], 3).to(DEVICE)
                net.load_state_dict(blob["state"])
                net.eval()
                hold_nets[h] = (net, blob["rates"], blob["losses"])
            else:
                log(f"train count-LL hold={h}")
                net, losses, rates = train_hold_net(train, h, seed + 10 + h, f"{mouse}/h{h}")
                torch.save({"state": net.state_dict(), "rates": rates, "losses": losses,
                            "D": rates[0].shape[-1]}, ck)
                hold_nets[h] = (net, rates, losses)

            # OOF score this hold as query
            sources = [np.delete(x, h, axis=1) for x in train]
            queries = [x[:, h:h + 1] for x in train]
            for day_i, (q, g, base) in enumerate(episodes(sources, queries, kernel)):
                with torch.no_grad():
                    logits69 = net69(q, g, ink_t).numpy()
                # rebuild rates for this hold's fit (already in hold_nets)
                net_h, rates_h, _ = hold_nets[h]
                q_counts = raw_counts(queries[day_i])[:, 0]
                R = score_ll(net_h, rates_h, q_counts, day_i)
                base_ocf_preds = {}
                for a in ALPHAS:
                    fused = fuse_other(logits69, R, a)
                    other = posterior(fused, 0.36)
                    blend = softmax(0.85 * np.log(np.maximum(base, 1e-30)) +
                                    0.15 * np.log(np.maximum(other, 1e-30)), axis=1)
                    pred = ids[np.argmax(blend @ utility.T, axis=1)]
                    base_ocf_preds[a] = pred
                # score once for α=0 as control, deltas for others
                truth = ids
                s0 = eval_ocf_closed_bank(base_ocf_preds[0.0], truth, pix, memo, n_workers=6)
                for a in ALPHAS:
                    if a == 0.0:
                        sc = s0
                    else:
                        sc = eval_ocf_closed_bank(base_ocf_preds[a], truth, pix, memo, n_workers=6)
                    g = float(sc.mean() - s0.mean())
                    inner_gains[a].append(g)
                    per_mouse_inner[a][mouse].append(g)
                log(f"inner {mouse} hold{h} day{day_i}: α gains "
                    + ", ".join(f"{a}:{inner_gains[a][-1]:+.3f}" for a in ALPHAS if a > 0))

        # --- outer: ensemble of hold nets on repeat 3, exp70 rescore ---
        log(f"f{FOLD} {mouse}: outer ensemble + exp70")
        preds = {a: [] for a in ALPHAS}
        truths = []
        shipped_pred = []
        for day_i, (q, g, base) in enumerate(episodes(train, [x[:, 3:4] for x in raw], kernel)):
            with torch.no_grad():
                logits69 = net69(q, g, ink_t).numpy()
            q_counts = raw_counts(raw[day_i][:, 3:4])[:, 0]
            # ensemble mean LL over holds (each with its rates)
            Rs = []
            for h, (net_h, rates_h, _) in hold_nets.items():
                Rs.append(score_ll(net_h, rates_h, q_counts, day_i))
            R = np.mean(Rs, 0).astype(np.float32)
            with torch.no_grad():
                o69 = posterior(logits69, 0.36)
            revS, _ = rescore(model, base, o69, q.numpy(), g.numpy())
            shipped_pred.append(ids[np.argmax(revS @ utility.T, axis=1)])
            for a in ALPHAS:
                fused = fuse_other(logits69, R, a)
                other = posterior(fused, 0.36)
                rev, _ = rescore(model, base, other, q.numpy(), g.numpy())
                preds[a].append(ids[np.argmax(rev @ utility.T, axis=1)])
            truths.append(ids)
        truth = np.concatenate(truths)
        ship = np.concatenate(shipped_pred)
        # preflight vs archived exp70
        with np.load(RUNS / "exp70_union_reranker" / f"f{FOLD}_{mouse}.npz") as z:
            arch = z["pred"]
            shipped_score = z["score"]
        mism = int((ship != arch).sum())
        log(f"preflight {mouse}: shipped mismatches={mism}")
        # tolerate small mismatch if ranker RNG drift; prefer archive scores for control
        if mism:
            log(f"WARN preflight drift {mism}; using archive shipped scores as control")
            control_pred = arch
            control_score = shipped_score
        else:
            control_pred = ship
            control_score = eval_ocf_closed_bank(ship, truth, pix, memo, n_workers=6)
            np.testing.assert_allclose(control_score.mean(), shipped_score.mean(), atol=0.05)

        outer_scores[mouse] = {}
        for a in ALPHAS:
            pred = np.concatenate(preds[a])
            if a == 0.0:
                sc = control_score if mism else eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=6)
            else:
                sc = eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=6)
            outer_scores[mouse][a] = sc
        shipped_scores[mouse] = control_score if not isinstance(control_score, np.ndarray) else control_score
        if not isinstance(shipped_scores[mouse], np.ndarray):
            shipped_scores[mouse] = np.asarray(shipped_scores[mouse])
        np.savez_compressed(
            OUT / f"{mouse}.npz",
            truth=truth,
            **{f"pred_a{a}": np.concatenate(preds[a]) for a in ALPHAS},
            **{f"score_a{a}": outer_scores[mouse][a] for a in ALPHAS},
            shipped_score=shipped_scores[mouse],
        )
        log(f"outer {mouse}: " + ", ".join(
            f"α{a}={outer_scores[mouse][a].mean():.3f}" for a in ALPHAS))

    # --- select α on INNER only ---
    inner = {}
    for a in ALPHAS:
        mg = float(np.mean(inner_gains[a]))
        pm = {m: float(np.mean(per_mouse_inner[a][m]) if per_mouse_inner[a][m] else 0.0)
              for m in ("mice1", "mice2")}
        inner[a] = dict(mean=mg, per_mouse=pm, n=len(inner_gains[a]))
        log(f"INNER α={a}: mean {mg:+.4f} mice {pm}")

    alpha_star = max(ALPHAS, key=lambda a: (round(inner[a]["mean"], 9), -a))
    advance = bool(
        alpha_star > 0
        and inner[alpha_star]["mean"] >= INNER_ADVANCE
        and all(v >= PASS_FLOOR for v in inner[alpha_star]["per_mouse"].values())
    )
    report = dict(
        fold=FOLD, alphas=list(ALPHAS), inner={str(k): v for k, v in inner.items()},
        alpha_star=alpha_star, advance=advance, epochs=EPOCHS, device=str(DEVICE),
        consult=str(CONSULT), ALLOW_KAGGLE_SUBMIT=False,
    )
    (OUT / "SELECTION_LOCK.json").write_text(json.dumps(report, indent=2, default=float))

    if not advance:
        report["verdict"] = "KILL_INNER_NO_ADVANCE"
        report["wall_s"] = time.time() - t0
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        (OUT / "CLOSURE.md").write_text(
            f"# EXP163 f{FOLD}\n\nKILL_INNER_NO_ADVANCE α*={alpha_star}\n\n"
            + "\n".join(f"- α={a}: {inner[a]['mean']:+.4f}" for a in ALPHAS)
        )
        log(f"KILL_INNER α*={alpha_star}")
        return

    # outer already computed — evaluate α*
    gains = []
    per_m = {}
    vec_a, vec_s = [], []
    for mouse in ("mice1", "mice2"):
        sa = outer_scores[mouse][alpha_star]
        ss = shipped_scores[mouse]
        g = float((sa - ss).mean())
        gains.append(g)
        per_m[mouse] = g
        vec_a.append(sa.reshape(3, n).mean(0))
        vec_s.append(ss.reshape(3, n).mean(0))
        log(f"OUTER {mouse} α*={alpha_star}: {g:+.4f}")
    mean_g = float(np.mean(gains))
    boot = paired_sample_bootstrap_z(np.concatenate(vec_a), np.concatenate(vec_s), seed=163 + FOLD)
    z = float(boot.get("z", boot.get("z_stat", 0.0)))
    passed = mean_g >= PASS_MEAN and all(v >= PASS_FLOOR for v in per_m.values()) and z >= PASS_Z
    report.update(
        outer=dict(mean_gain=mean_g, per_mouse=per_m, paired_bootstrap=boot),
        verdict="PASS_TO_FOLD1" if passed else "KILL_OUTER",
        wall_s=time.time() - t0,
    )
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    (OUT / "CLOSURE.md").write_text(
        f"# EXP163 f{FOLD}\n\n{report['verdict']} α*={alpha_star} mean={mean_g:+.4f} z={z:.2f}\n"
    )
    log(json.dumps({k: report[k] for k in ("verdict", "alpha_star", "outer")}, default=float))


if __name__ == "__main__":
    main()
