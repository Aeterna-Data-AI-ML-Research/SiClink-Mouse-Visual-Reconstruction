"""EXP165 — T3 full-gallery Retriever with hard-error upweight (deep overnight).

Consult: .cache_tmp/overnight_deep_2026-12-08_consult/answer.md

Tower: 4U→1024→1024→256 (+ visual ink→256). Encode support repeats then average;
gallery = 0.5*same-day + 0.5*shared. Full-bank CE; after first third of training add
log(2) to top-32 wrong logits (loss only). Fuse scale-matched logits into exp69 at
α∈{0,.25,.5,1}. Inner OOF on nested blend; outer stock exp70 rescore.

Usage: FOLD=0 python scripts/run_exp165_t3_full_gallery.py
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
    read_recording, episodes, train_model, posterior, ExactPairOCFMemo,
)
from scripts.exp66_visual_retrieval import neural_features  # noqa: E402
from scripts.exp70_union_reranker import ranker, rescore  # noqa: E402
from siclink.ocf_bank import eval_ocf_closed_bank  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

FOLD = int(os.environ.get("FOLD", "0"))
ALPHAS = (0.0, 0.25, 0.5, 1.0)
EPOCHS = int(os.environ.get("E165_EPOCHS", "48"))
N_PASSES = int(os.environ.get("E165_PASSES", "20"))
Q_BATCH = int(os.environ.get("E165_QBATCH", "256"))
LR = 4.5e-4
HARD_LOG2 = float(np.log(2.0))
INNER_ADVANCE = 0.10
PASS_MEAN, PASS_FLOOR, PASS_Z = 0.30, -0.15, 2.5
OUT = RUNS / "exp165_t3_full_gallery" / f"f{FOLD}"
CONSULT = ROOT / ".cache_tmp" / "overnight_deep_2026-12-08_consult" / "answer.md"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
HB = OUT / "heartbeat.json"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e165] {msg}", flush=True)
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        HB.write_text(json.dumps({"t": time.time(), "msg": msg[-200:]}))
    except Exception:
        pass


class FullGallery(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(width, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(1024, 1024), nn.GELU(),
            nn.Linear(1024, 256),
        )
        self.visual = nn.Linear(256, 256, bias=False)

    def encode(self, x):
        return F.normalize(self.encoder(x), dim=-1)

    def forward(self, q, g, ink):
        # q (B,D), g (G,D) or (B,G,D) — we use shared gallery (G,D)
        query = self.encode(q)
        templates = F.normalize(self.encode(g) + self.visual(ink), dim=-1)
        return 12.0 * query @ templates.T


def row_scale_match(R, L_ref):
    rs = R.std(1, keepdims=True) + 1e-6
    ls = L_ref.std(1, keepdims=True) + 1e-6
    return (R - R.mean(1, keepdims=True)) * (ls / rs)


def build_templates(train, features_fn=neural_features):
    feats = [features_fn(x) for x in train]
    means = [x.mean((0, 1)) for x in feats]
    scales = [np.maximum(0.12, x.std((0, 1))) for x in feats]
    templates = [(x.mean(1) - m) / s for x, m, s in zip(feats, means, scales)]
    shared = np.mean(templates, 0)
    return feats, means, scales, templates, shared


def train_full(train, ink, seed, tag):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    feats, means, scales, templates, shared = build_templates(train)
    width = feats[0].shape[-1]
    net = FullGallery(width).to(DEVICE)
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params >= 300_000, n_params
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.02)
    ink_d = ink.to(DEVICE)

    # episodes: each hold of each day
    bank = []
    for h in range(train[0].shape[1]):
        for d, x in enumerate(feats):
            q = (x[:, h] - means[d]) / scales[d]
            g = 0.5 * templates[d] + 0.5 * shared
            # encode support before averaging: mean over other reps' encoded? Codex: encode then avg
            # approximate with already-averaged templates (stock) — encode path in forward
            bank.append((q.astype(np.float32), g.astype(np.float32), d))

    losses = []
    G = bank[0][0].shape[0]
    net.train()
    for ep in range(EPOCHS):
        total = count = 0.0
        hard_boost = ep >= EPOCHS // 3
        for _pass in range(N_PASSES):
            for bi in rng.permutation(len(bank)):
                q_np, g_np, _ = bank[bi]
                q_all = torch.from_numpy(q_np).to(DEVICE)
                g = torch.from_numpy(g_np).to(DEVICE)
                perm = rng.permutation(G)
                for s0 in range(0, G, Q_BATCH):
                    ix = perm[s0:s0 + Q_BATCH]
                    q = q_all[ix]
                    # recompute gallery each step so backward graph is fresh
                    # (do not name this `templates` — that shadows the numpy glyph bank)
                    gal = F.normalize(net.encode(g) + net.visual(ink_d), dim=-1)
                    query = net.encode(q)
                    logits = 12.0 * query @ gal.T
                    if hard_boost:
                        with torch.no_grad():
                            wrong = logits.clone()
                            wrong.scatter_(1, torch.from_numpy(ix).to(DEVICE).view(-1, 1), -1e9)
                            topk = torch.topk(wrong, 32, dim=1).indices
                        boost = torch.zeros_like(logits)
                        boost.scatter_(1, topk, HARD_LOG2)
                        logits_loss = logits + boost
                    else:
                        logits_loss = logits
                    loss = F.cross_entropy(logits_loss, torch.from_numpy(ix).to(DEVICE))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    total += float(loss.item())
                    count += 1
                    if DEVICE.type == "mps" and count % 40 == 0:
                        torch.mps.synchronize()
        losses.append(total / max(count, 1))
        if ep % 2 == 0 or ep == EPOCHS - 1:
            log(f"{tag} ep{ep} loss={losses[-1]:.4f} params={n_params} hard={hard_boost} steps={count}")
    assert losses[-1] <= losses[0] * 1.05 or min(losses) < losses[0], losses
    net.eval()
    return net, losses, (means, scales, templates, shared)


@torch.no_grad()
def score_net(net, q_np, g_np, ink):
    q = torch.from_numpy(q_np.astype(np.float32)).to(DEVICE)
    g = torch.from_numpy(g_np.astype(np.float32)).to(DEVICE)
    return net(q, g, ink.to(DEVICE)).cpu().numpy().astype(np.float32)


def fuse(logits69, R, alpha):
    if alpha == 0:
        return logits69
    return logits69 + alpha * row_scale_match(R, logits69)


def main():
    assert CONSULT.exists()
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
    ckpt_dir = OUT / "ckpts"
    ckpt_dir.mkdir(exist_ok=True)

    inner_gains = {a: [] for a in ALPHAS}
    per_mouse_inner = {a: {m: [] for m in ("mice1", "mice2")} for a in ALPHAS}
    outer_scores, shipped_scores = {}, {}

    for mouse in ("mice1", "mice2"):
        raw = [read_recording(root, next(e for e in blocks if e["split"] == "train" and
               (e["mouse"], e["session"]) == (mouse, s)))[0][ids] for s in sp.train_sessions]
        train = [x[:, :3] for x in raw]
        seed = 1650 + FOLD * 2 + int(mouse[-1])
        log(f"f{FOLD} {mouse}: shipped exp69+ranker")
        model = ranker(train, kernel, ink_t, seed + 1000)
        net69, _ = train_model(train, kernel, ink_t, seed)

        hold_nets = {}
        for h in range(3):
            ck = ckpt_dir / f"{mouse}_h{h}.pt"
            sources = [np.delete(x, h, axis=1) for x in train]
            if ck.exists():
                blob = torch.load(ck, map_location=DEVICE, weights_only=False)
                net = FullGallery(blob["width"]).to(DEVICE)
                net.load_state_dict(blob["state"])
                net.eval()
                hold_nets[h] = (net, blob["meta"], blob["losses"])
                log(f"reuse {ck.name}")
            else:
                log(f"train full-gallery hold={h}")
                net, losses, meta = train_full(sources, ink_t, seed + 20 + h, f"{mouse}/h{h}")
                width = neural_features(sources[0]).shape[-1]
                torch.save({"state": net.state_dict(), "meta": meta, "losses": losses, "width": width}, ck)
                hold_nets[h] = (net, meta, losses)

            queries = [x[:, h:h + 1] for x in train]
            means, scales, templates, shared = hold_nets[h][1]
            for day_i, (q, g, base) in enumerate(episodes(sources, queries, kernel)):
                with torch.no_grad():
                    logits69 = net69(q, g, ink_t).numpy()
                q_np = (neural_features(queries[day_i])[:, 0] - means[day_i]) / scales[day_i]
                g_np = 0.5 * templates[day_i] + 0.5 * shared
                R = score_net(hold_nets[h][0], q_np, g_np, ink_t)
                preds = {}
                for a in ALPHAS:
                    other = posterior(fuse(logits69, R, a), 0.36)
                    blend = softmax(0.85 * np.log(np.maximum(base, 1e-30)) +
                                    0.15 * np.log(np.maximum(other, 1e-30)), axis=1)
                    preds[a] = ids[np.argmax(blend @ utility.T, axis=1)]
                s0 = eval_ocf_closed_bank(preds[0.0], ids, pix, memo, n_workers=6)
                for a in ALPHAS:
                    sc = s0 if a == 0.0 else eval_ocf_closed_bank(preds[a], ids, pix, memo, n_workers=6)
                    gain = float(sc.mean() - s0.mean())
                    inner_gains[a].append(gain)
                    per_mouse_inner[a][mouse].append(gain)
                log(f"inner {mouse} h{h} d{day_i}: "
                    + ", ".join(f"{a}:{inner_gains[a][-1]:+.3f}" for a in ALPHAS if a > 0))

        # outer ensemble
        log(f"outer {mouse}")
        preds = {a: [] for a in ALPHAS}
        ship_p = []
        truths = []
        for day_i, (q, g, base) in enumerate(episodes(train, [x[:, 3:4] for x in raw], kernel)):
            with torch.no_grad():
                logits69 = net69(q, g, ink_t).numpy()
                o69 = posterior(logits69, 0.36)
            revS, _ = rescore(model, base, o69, q.numpy(), g.numpy())
            ship_p.append(ids[np.argmax(revS @ utility.T, axis=1)])
            Rs = []
            for h, (net, meta, _) in hold_nets.items():
                means, scales, templates, shared = meta
                # standardize query with train-day stats (day_i)
                q_np = (neural_features(raw[day_i][:, 3:4])[:, 0] - means[day_i]) / scales[day_i]
                g_np = 0.5 * templates[day_i] + 0.5 * shared
                Rs.append(score_net(net, q_np, g_np, ink_t))
            R = np.mean(Rs, 0).astype(np.float32)
            for a in ALPHAS:
                other = posterior(fuse(logits69, R, a), 0.36)
                rev, _ = rescore(model, base, other, q.numpy(), g.numpy())
                preds[a].append(ids[np.argmax(rev @ utility.T, axis=1)])
            truths.append(ids)
        truth = np.concatenate(truths)
        ship = np.concatenate(ship_p)
        with np.load(RUNS / "exp70_union_reranker" / f"f{FOLD}_{mouse}.npz") as z:
            arch, shipped_score = z["pred"], z["score"]
        mism = int((ship != arch).sum())
        log(f"preflight {mouse} mismatches={mism}")
        control = shipped_score if mism else eval_ocf_closed_bank(ship, truth, pix, memo, n_workers=6)
        shipped_scores[mouse] = np.asarray(control)
        outer_scores[mouse] = {}
        for a in ALPHAS:
            pred = np.concatenate(preds[a])
            if a == 0.0:
                outer_scores[mouse][a] = shipped_scores[mouse]
            else:
                outer_scores[mouse][a] = eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=6)
        np.savez_compressed(
            OUT / f"{mouse}.npz", truth=truth,
            **{f"pred_a{a}": np.concatenate(preds[a]) for a in ALPHAS},
            **{f"score_a{a}": outer_scores[mouse][a] for a in ALPHAS},
            shipped_score=shipped_scores[mouse],
        )
        log(f"outer {mouse}: " + ", ".join(f"α{a}={outer_scores[mouse][a].mean():.3f}" for a in ALPHAS))

    inner = {}
    for a in ALPHAS:
        mg = float(np.mean(inner_gains[a]))
        pm = {m: float(np.mean(per_mouse_inner[a][m])) for m in ("mice1", "mice2")}
        inner[a] = dict(mean=mg, per_mouse=pm)
        log(f"INNER α={a}: {mg:+.4f} {pm}")
    alpha_star = max(ALPHAS, key=lambda a: (round(inner[a]["mean"], 9), -a))
    advance = bool(
        alpha_star > 0
        and inner[alpha_star]["mean"] >= INNER_ADVANCE
        and all(v >= PASS_FLOOR for v in inner[alpha_star]["per_mouse"].values())
    )
    report = dict(
        fold=FOLD, alpha_star=alpha_star, advance=advance,
        inner={str(k): v for k, v in inner.items()},
        epochs=EPOCHS, device=str(DEVICE), ALLOW_KAGGLE_SUBMIT=False,
    )
    (OUT / "SELECTION_LOCK.json").write_text(json.dumps(report, indent=2, default=float))
    if not advance:
        report.update(verdict="KILL_INNER_NO_ADVANCE", wall_s=time.time() - t0)
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        (OUT / "CLOSURE.md").write_text(f"# EXP165 f{FOLD}\n\nKILL_INNER α*={alpha_star}\n")
        log(f"KILL_INNER α*={alpha_star}")
        return

    gains, per_m, vec_a, vec_s = [], {}, [], []
    for mouse in ("mice1", "mice2"):
        sa, ss = outer_scores[mouse][alpha_star], shipped_scores[mouse]
        g = float((sa - ss).mean())
        gains.append(g)
        per_m[mouse] = g
        vec_a.append(sa.reshape(3, n).mean(0))
        vec_s.append(ss.reshape(3, n).mean(0))
    mean_g = float(np.mean(gains))
    boot = paired_sample_bootstrap_z(np.concatenate(vec_a), np.concatenate(vec_s), seed=165 + FOLD)
    z = float(boot.get("z", boot.get("z_stat", 0.0)))
    passed = mean_g >= PASS_MEAN and all(v >= PASS_FLOOR for v in per_m.values()) and z >= PASS_Z
    report.update(
        outer=dict(mean_gain=mean_g, per_mouse=per_m, paired_bootstrap=boot),
        verdict="PASS_TO_FOLD1" if passed else "KILL_OUTER",
        wall_s=time.time() - t0,
    )
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    (OUT / "CLOSURE.md").write_text(
        f"# EXP165 f{FOLD}\n\n{report['verdict']} α*={alpha_star} mean={mean_g:+.4f} z={z:.2f}\n"
    )
    log(json.dumps({k: report[k] for k in ("verdict", "alpha_star", "outer")}, default=float))


if __name__ == "__main__":
    main()
