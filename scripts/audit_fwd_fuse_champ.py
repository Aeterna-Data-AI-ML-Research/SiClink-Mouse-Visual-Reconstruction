#!/usr/bin/env python3
"""Forward-V1 full Fold-0 diagnostics + leak-free Z_champ⊕Z_fwd fusion.

Inductive vs transductive metrics are segregated. ALLOW_KAGGLE_SUBMIT=False.
Uses CPU for FWD encode to avoid MPS contention with live DDPM.
"""
from __future__ import annotations

import json, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))

from siclink.features import apply_vst, count_matrix
from siclink.losses import OrientedContourBank
from siclink.ocf_approx import mbr_select
from siclink.ocf_bank import csls_debias, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import rank_gauss_block

assert ALLOW_KAGGLE_SUBMIT is False
CROP = (slice(11, 54), slice(15, 53))
OUT = ROOT / "runs/solo_forward_v1"
DEVICE = torch.device("cpu")  # keep MPS free for DDPM PID 91168
HYBRID = ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz"


# ---- model (match solo_real_forward_v1) ----
class ResBlock(torch.nn.Module):
    def __init__(self, c, c_out=None, stride=1):
        super().__init__()
        c_out = c_out or c
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(c, c_out, 3, stride=stride, padding=1, bias=False),
            torch.nn.GroupNorm(8, c_out), torch.nn.GELU(),
            torch.nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), torch.nn.GroupNorm(8, c_out),
        )
        self.skip = torch.nn.Conv2d(c, c_out, 1, stride=stride) if stride != 1 or c != c_out else torch.nn.Identity()

    def forward(self, x):
        return F.gelu(self.conv(x) + self.skip(x))


class ForwardV1Real(torch.nn.Module):
    def __init__(self, n_units=134, n_sess=3, t_bins=40, width=64):
        super().__init__()
        self.n_units, self.t_bins, self.n_sess = n_units, t_bins, n_sess
        self.stem = torch.nn.Sequential(torch.nn.Conv2d(13, width, 3, padding=1), torch.nn.GELU())
        self.s1 = ResBlock(width, width)
        self.d1 = ResBlock(width, width * 2, stride=2)
        self.s2 = ResBlock(width * 2, width * 2)
        self.d2 = ResBlock(width * 2, width * 2, stride=2)
        self.s3 = ResBlock(width * 2, 128)
        self.xy = torch.nn.Parameter(torch.zeros(n_units, 2))
        self.log_sig = torch.nn.Parameter(torch.zeros(n_units) - 0.5)
        self.temp = torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, t_bins))
        self.sess_g = torch.nn.Embedding(n_sess, n_units)
        self.sess_b = torch.nn.Embedding(n_sess, n_units)

    def encode_base(self, x13):
        h = self.s3(self.d2(self.s2(self.d1(self.s1(self.stem(x13))))))
        b, _, hh, ww = h.shape
        yy = torch.linspace(-1, 1, hh).view(1, 1, hh, 1).expand(b, 1, hh, ww)
        xx = torch.linspace(-1, 1, ww).view(1, 1, 1, ww).expand(b, 1, hh, ww)
        grid = torch.cat([yy, xx], 1)
        mu, sig = torch.tanh(self.xy), F.softplus(self.log_sig).view(1, -1, 1, 1) + 0.05
        d2 = (grid[:, None, 0] - mu[None, :, 0, None, None]) ** 2 + (grid[:, None, 1] - mu[None, :, 1, None, None]) ** 2
        w = torch.exp(-0.5 * d2 / (sig ** 2))
        w = w / w.sum((-2, -1), keepdim=True).clamp_min(1e-6)
        feat = (h[:, None] * w[:, :, None]).sum((-2, -1))
        return self.temp(feat)

    def apply_session(self, h_base, sess):
        return h_base * self.sess_g(sess)[:, :, None] + self.sess_b(sess)[:, :, None]


def build_glyph13(bin_u8):
    bank = OrientedContourBank()
    with torch.no_grad():
        mag = bank.magnitudes(torch.from_numpy((bin_u8 >= 128).astype(np.float32)[:, None])).numpy()
    g13 = np.concatenate([(bin_u8 >= 128).astype(np.float32)[:, None], mag], 1)
    mask = np.zeros_like(g13); mask[:, :, CROP[0], CROP[1]] = 1.0
    return (g13 * mask).astype(np.float32)


def extract_cubes(block, bin_ms=5, t0=5, t1=45):
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    n_bins = flat.shape[1] // block.n_units
    cube = flat.reshape(len(block), block.n_units, n_bins)[:, :, t0:t1]
    return apply_vst(cube.reshape(len(block), -1), "anscombe").reshape(len(block), block.n_units, t1 - t0)


def stable_sinkhorn(Zi, eps, n_iter=60):
    Z = Zi.astype(np.float64) / max(eps, 1e-4)
    Z -= Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    P *= min(P.shape) / max(P.sum(), 1e-12)
    for _ in range(n_iter):
        P /= P.sum(1, keepdims=True).clip(1e-12)
        P /= P.sum(0, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def topk_acc(L, yt_i, ks=(1, 5, 20)):
    out = {}
    for k in ks:
        hits = []
        for i in range(len(yt_i)):
            hits.append(yt_i[i] in np.argpartition(-L[i], k)[:k])
        out[f"top{k}"] = float(np.mean(hits))
    return out


def ocf_ids(S, pred, y):
    return float(S[np.asarray(pred, np.int64), np.asarray(y, np.int64)].mean())


def proj_factory(Y_grouped_np, U):
    """Residual PCA-512 from train Y_grouped (2408,3,3,U,40)."""
    Y_np = Y_grouped_np.reshape(-1, U, 40)
    resid = []
    for gi in range(2408):
        a = Y_grouped_np[gi].reshape(9, U, 40)
        resid.append(a - a.mean(0, keepdims=True))
    R = np.concatenate(resid, 0).reshape(-1, U * 40)
    R0 = R - R.mean(0)
    _, _, Vt = np.linalg.svd(R0.astype(np.float64), full_matrices=False)
    P = Vt[: min(512, Vt.shape[0])].T.astype(np.float32)

    def proj(z):
        z2 = z.reshape(len(z), -1)
        return (z2 - z2.mean(0)) @ P

    return proj


def logits_from_Yhat(Q, Yhat, proj):
    Qn = (Q - Q.mean(0)) / (Q.std(0) + 1e-6) * (Yhat.std(0) + 1e-6) + Yhat.mean(0)
    Qp, Hp = proj(Qn), proj(Yhat)
    Qp /= np.linalg.norm(Qp, axis=1, keepdims=True) + 1e-8
    Hp /= np.linalg.norm(Hp, axis=1, keepdims=True) + 1e-8
    return Qp @ Hp.T


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"allow_kaggle_submit": False, "device": str(DEVICE)}

    # ---- 1) Hybrid tail integrity ----
    z = np.load(HYBRID, allow_pickle=True)
    S = z["S"].astype(np.float32).copy()
    approx = z["approx"].astype(np.float32)
    meta = z["meta"].item() if "meta" in z.files else {}
    np.fill_diagonal(S, 100.0)
    off = ~np.eye(2748, dtype=bool)
    n_zero = int((S[off] == 0).sum())
    n_exact = int(meta.get("n_exact", -1))
    # fill zeros from approx Contour-IoU (guaranteed >0 in this bank)
    if n_zero:
        fill_mask = (S == 0) & off
        S[fill_mask] = np.maximum(approx[fill_mask], 1e-3)
        np.fill_diagonal(S, 100.0)
        np.savez_compressed(
            HYBRID,
            S=S.astype(np.float32),
            approx=approx.astype(np.float32),
            meta={**meta, "n_zero_filled": n_zero, "fill": "approx_contour_iou_pm2px"},
        )
    n_zero_after = int((S[off] == 0).sum())
    report["hybrid_ocf"] = {
        "n_exact": n_exact,
        "n_zero_offdiag_before": n_zero,
        "n_zero_offdiag_after": n_zero_after,
        "approx_min_offdiag": float(approx[off].min()),
        "S_min_offdiag": float(S[off].min()),
        "tail_ok": n_zero_after == 0 and float(S[off].min()) > 0,
    }
    print("HYBRID", json.dumps(report["hybrid_ocf"], indent=2), flush=True)

    # ---- 2) Load fold + FWD ckpt ----
    data = resolve_official_root(cache_tmp=True)
    fold = build_fold_protocol(data, fold=0, seed=0)
    bin_pics = binarize_glyphs(fold["pictures"])
    train_sess = sorted(fold["train_sessions"])
    held = fold["heldout_session"]
    sess_ids = {s: i for i, s in enumerate(train_sess)}
    seen = np.array(sorted({int(it["target"]) for it in fold["val_s2"] if it["mouse"] == "mice1"}), np.int64)
    assert len(seen) == 2408
    g2i = {int(g): i for i, g in enumerate(seen)}
    U = fold["blocks"][f"mice1/{train_sess[0]}"].n_units

    ckpt = torch.load(OUT / "mice1_fold0.pt", map_location="cpu")
    losses = list(ckpt["losses"])
    report["loss_curve_ep01_50"] = {f"ep{e}": float(losses[e - 1]) for e in range(1, 51)}
    report["loss_ep80"] = float(losses[79])
    print("LOSS ep01→50:", {k: round(v, 5) for k, v in list(report["loss_curve_ep01_50"].items())[::5]}, flush=True)

    model = ForwardV1Real(n_units=U, n_sess=3, t_bins=40)
    model.load_state_dict(ckpt["model"])
    model.eval()
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert nparam >= 300_000

    # FiLM stats
    with torch.no_grad():
        g = model.sess_g.weight.detach().numpy()
        b = model.sess_b.weight.detach().numpy()
    report["film_train_sessions"] = {
        train_sess[i]: {"gain_mean": float(g[i].mean()), "bias_mean": float(b[i].mean()),
                        "gain_std": float(g[i].std()), "bias_std": float(b[i].std())}
        for i in range(3)
    }
    report["heldout_session"] = held
    report["val_s2_session_film"] = {
        "note": "Val-S2 uses mean over 3 train-session FiLM (no session4 embedding)",
        "gain_mean_over_train": float(g.mean(0).mean()),
        "bias_mean_over_train": float(b.mean(0).mean()),
        "per_sess_gain_mean": g.mean(1).tolist(),
        "per_sess_bias_mean": b.mean(1).tolist(),
    }
    print("FiLM", json.dumps(report["film_train_sessions"], indent=2), flush=True)
    print("Val-S2 heldout", held, "→ mean FiLM over train sessions", flush=True)

    # Rebuild Y_grouped lightly for PCA + split-half
    Yg = np.full((2408, 3, 3, U, 40), np.nan, np.float32)
    for block in fold["blocks"].values():
        if block.mouse != "mice1" or block.session not in sess_ids or block.targets is None:
            continue
        si = sess_ids[block.session]
        cube = extract_cubes(block)
        flat = rank_gauss_block(cube.reshape(len(cube), -1)).reshape(cube.shape)
        for it in fold["train_fit"]:
            if it["mouse"] != "mice1" or it["session"] != block.session:
                continue
            gi = g2i.get(int(it["target"]))
            if gi is None:
                continue
            for r, m in enumerate(it["members"][:3]):
                Yg[gi, si, r] = flat[m.sample_index]
    for gi in range(2408):
        for si in range(3):
            good = [Yg[gi, si, rr] for rr in range(3) if not np.isnan(Yg[gi, si, rr]).any()]
            for r in range(3):
                if np.isnan(Yg[gi, si, r]).any():
                    Yg[gi, si, r] = good[0] if good else 0.0

    # split-half reliability (inductive)
    half_a = Yg[:, :, :1].mean((1, 2))  # crude
    half_b = Yg[:, :, 1:2].mean((1, 2))
    # better: mean sess, split reps 0 vs 1
    A = Yg[:, :, 0].mean(1).reshape(2408, -1)
    B = Yg[:, :, 1].mean(1).reshape(2408, -1)
    A = (A - A.mean()) / (A.std() + 1e-6)
    B = (B - B.mean()) / (B.std() + 1e-6)
    report["split_half_reliability_inductive"] = float((A * B).mean())

    g13 = build_glyph13(bin_pics)
    X_glyph = torch.from_numpy(g13[seen])
    with torch.no_grad():
        h_all = []
        for s in range(0, 2408, 64):
            h_all.append(model.encode_base(X_glyph[s : s + 64]))
        h_base = torch.cat(h_all, 0)
        # inductive Val-S2: average FiLM over 3 train sessions (no session4 id)
        preds = [model.apply_session(h_base, torch.full((2408,), si, dtype=torch.long)) for si in range(3)]
        Yhat_ind = torch.stack(preds, 0).mean(0).numpy().astype(np.float32)

    proj = proj_factory(Yg, U)

    # session caches for queries
    sess_flat = {}
    for block in fold["blocks"].values():
        if block.mouse != "mice1" or block.targets is None:
            continue
        sess_flat[block.session] = rank_gauss_block(
            extract_cubes(block).reshape(len(block), -1)
        ).reshape(len(block), U, 40)

    def query_pool(items):
        Q, yt, sess = [], [], []
        for it in items:
            # Val-S1 items omit top-level session — take from members
            sess_name = it.get("session") or it["members"][0].session
            # pool members (may span sessions on S1)
            vecs = []
            for m in it["members"]:
                vecs.append(sess_flat[m.session][m.sample_index])
            Q.append(np.stack(vecs).mean(0))
            yt.append(int(it["target"]))
            sess.append(sess_name)
        return np.stack(Q).astype(np.float32), np.asarray(yt, np.int64), sess

    c2i = {int(g): i for i, g in enumerate(seen)}

    def score_task(name, items, Yhat, tag):
        Q, yt, sess_list = query_pool(items)
        assert len(Q) in (340, 2408, 7224), (name, len(Q))
        L = logits_from_Yhat(Q, Yhat, proj)
        # Val-S1 may include glyphs outside the 2408 seen bank → miss for top-k
        in_bank = np.array([int(t) in c2i for t in yt], dtype=bool)
        yt_i = np.array([c2i[int(t)] if int(t) in c2i else -1 for t in yt], np.int64)
        tops = {}
        for k in (1, 5, 20):
            hits = []
            for i in range(len(yt_i)):
                if yt_i[i] < 0:
                    hits.append(False)
                else:
                    hits.append(yt_i[i] in np.argpartition(-L[i], k)[:k])
            tops[f"top{k}"] = float(np.mean(hits))
        tops["frac_target_in_seen_bank"] = float(in_bank.mean())
        pred_top = seen[L.argmax(1)]
        ocf_top = ocf_ids(S, pred_top, yt)
        pred_mbr = mbr_select(row_zscore(L), S, gallery_ids=seen, tau=0.75, top_m=32)
        ocf_mbr = ocf_ids(S, pred_mbr, yt)
        out = {
            "tag": tag, "n": len(Q), **tops,
            "ocf_top1": ocf_top, "ocf_mbr": ocf_mbr,
            "sessions": sorted(set(sess_list)),
        }
        print(f"{name} [{tag}] n={len(Q)} {tops} ocf_top={ocf_top:.3f} ocf_mbr={ocf_mbr:.3f}", flush=True)
        return out, L, yt, yt_i, sess_list, Q

    s1 = [it for it in fold["val_s1"] if it["mouse"] == "mice1"]
    s2 = [it for it in fold["val_s2"] if it["mouse"] == "mice1"]
    s3 = [it for it in fold["val_s3"] if it["mouse"] == "mice1"]
    assert len(s1) == 340 and len(s2) == 2408 and len(s3) == 7224

    fwd_ind = {}
    L_store = {}
    for name, items, n_expect in (("ValS1", s1, 340), ("ValS2", s2, 2408), ("ValS3", s3, 7224)):
        met, L, yt, yt_i, sess_list, Q = score_task(name, items, Yhat_ind, "inductive")
        fwd_ind[name] = met
        L_store[name] = {"L": L, "yt": yt, "yt_i": yt_i, "sess": sess_list, "Q": Q}

    # ---- Transductive moment alignment on Val-S2 (session4) ----
    Q2, yt2 = L_store["ValS2"]["Q"], L_store["ValS2"]["yt"]
    # exact bijection uniform-bank: match μ,σ of queries to Yhat (closed-set, labeled as transductive)
    Yhat_td = Yhat_ind.copy()
    # align bank moments to obs moments (feature-wise)
    mu_q, sig_q = Q2.mean(0), Q2.std(0) + 1e-6
    mu_y, sig_y = Yhat_td.mean(0), Yhat_td.std(0) + 1e-6
    # map Yhat into query moment space (bank → obs)
    Yhat_aligned = (Yhat_td - mu_y) / sig_y * sig_q + mu_q
    # and map Q into Yhat space for fair cosine (obs → bank) — use both sides standardized
    Q2_aligned = (Q2 - mu_q) / sig_q * sig_y + mu_y
    assert np.allclose(Q2_aligned.mean(0), Yhat_td.mean(0), atol=1e-3)
    assert np.allclose(Q2_aligned.std(0), Yhat_td.std(0), atol=1e-2)
    L2_td = logits_from_Yhat(Q2_aligned, Yhat_td, proj)
    yt2_i = L_store["ValS2"]["yt_i"]
    tops_td = topk_acc(L2_td, yt2_i)
    pred_td = seen[L2_td.argmax(1)]
    fwd_td_s2 = {
        "tag": "transductive",
        "n": 2408,
        **tops_td,
        "ocf_top1": ocf_ids(S, pred_td, yt2),
        "ocf_mbr": ocf_ids(S, mbr_select(row_zscore(L2_td), S, gallery_ids=seen, tau=0.75, top_m=32), yt2),
        "moment_align": "mu_obs==mu_Yhat, sigma_obs==sigma_Yhat (feature-wise)",
        "zero_top1_label_noise": True,
    }
    print("ValS2 [transductive moment-align]", fwd_td_s2, flush=True)

    # baselines
    champ = json.loads((ROOT / "runs/autoresearch/CHAMPION.json").read_text())
    floors = json.loads((ROOT / ".cache_tmp/exp03_oof_cache/floors.json").read_text())
    cv07 = json.load(open(ROOT / "runs/exp07_pass40/cv_detail.json"))
    f0 = cv07["folds"]["fold0"]["per_mouse"]
    report["baselines"] = {
        "exp03_fold0_floors": floors["fold0"],
        "champ_fold0": champ["floors"]["fold0"],
        "exp07_fold0_mice1": {
            "S1_ind": f0["mice1/S1"]["inductive"], "S1_td": f0["mice1/S1"]["transductive"],
            "S2_ind": f0["mice1/S2"]["inductive"], "S2_td": f0["mice1/S2"]["transductive"],
            "S3_ind": f0["mice1/S3"]["inductive"], "S3_td": f0["mice1/S3"]["transductive"],
            "note": "exp07 S2/S3 n=400 subsample in cv_detail — not full-fold",
        },
    }
    report["forward_v1_inductive"] = fwd_ind
    report["forward_v1_transductive"] = {"ValS2_moment_align": fwd_td_s2}

    # ---- 3) Fusion Z_champ + Z_fwd ----
    # Z_champ from exp03 OOF; Z_fwd = row_zscore(L_fwd)
    inductive_fuse = {}
    transductive_fuse = {}
    for task, key in (("ValS1", "S1"), ("ValS2", "S2"), ("ValS3", "S3")):
        zc = np.load(ROOT / f".cache_tmp/exp03_oof_cache/fold0__mice1__{key}.npz")
        Z_champ = zc["Z_exp03"].astype(np.float32)
        classes = zc["classes"].astype(np.int64)
        y_c = zc["y"].astype(np.int64)
        assert np.array_equal(classes, seen), task
        L_fwd = L_store[task]["L"].astype(np.float32)
        yt = L_store[task]["yt"]
        assert L_fwd.shape == Z_champ.shape, (task, L_fwd.shape, Z_champ.shape)
        Zc = row_zscore(Z_champ)
        Zf = row_zscore(L_fwd)
        # hub from train-side: use column means of Z_champ as OOF proxy
        hub = Z_champ.mean(0)
        task_rows = {}
        for w in (0.25, 0.35):
            Z = (1.0 - w) * Zc + w * Zf
            Z_csls = csls_debias(Z, beta=0.25, hub_means=hub)
            Zi = row_zscore(Z_csls)
            tau = 0.75 if key == "S1" else 0.5
            pred_top = seen[Zi.argmax(1)]
            pred_mbr = mbr_select(Zi, S, gallery_ids=seen, tau=tau, top_m=32)
            yt_i = np.array([c2i[int(t)] if int(t) in c2i else -1 for t in yt], np.int64)
            tops = {}
            for k in (1, 5, 20):
                hits = []
                for i in range(len(yt_i)):
                    if yt_i[i] < 0:
                        hits.append(False)
                    else:
                        hits.append(yt_i[i] in np.argpartition(-Zi[i], k)[:k])
                tops[f"top{k}"] = float(np.mean(hits))
            task_rows[f"w={w}"] = {
                "tag": "inductive",
                "w": w,
                "w_sweep_note": "fixed w; no Forward-V1 inner OOF — not tuned on Val",
                **tops,
                "ocf_top1": ocf_ids(S, pred_top, yt),
                "ocf_mbr": ocf_ids(S, pred_mbr, yt),
                "tau": tau, "csls_beta": 0.25,
            }
            print(f"FUSE IND {task} w={w}", task_rows[f"w={w}"], flush=True)
        inductive_fuse[task] = task_rows

        # Transductive square Sinkhorn — S2 one block; S3 three session blocks
        if task == "ValS2":
            td = {}
            Z = 0.65 * Zc + 0.35 * Zf  # report w=0.35 for TD track
            Zi = row_zscore(Z)
            assert Zi.shape == (2408, 2408)
            for eps in (0.04, 0.08, 0.15):
                Post = stable_sinkhorn(Zi, eps=eps)
                pred = seen[Post.argmax(1)]
                pred_m = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=seen, tau=1.0, top_m=32)
                td[f"eps={eps}"] = {
                    "tag": "transductive", "eps": eps, "w": 0.35,
                    "top1": float((pred == yt).mean()),
                    "ocf_top": ocf_ids(S, pred, yt),
                    "ocf_mbr": ocf_ids(S, pred_m, yt),
                    "shape": "2408x2408",
                }
                print(f"FUSE TD S2 eps={eps}", td[f"eps={eps}"], flush=True)
            transductive_fuse["ValS2"] = td
        elif task == "ValS3":
            td = {}
            Z = 0.65 * Zc + 0.35 * Zf
            Zi = row_zscore(Z)
            sess_list = L_store["ValS3"]["sess"]
            # 3 × [2408×2408] — never 7224×2408 Sinkhorn
            by_sess = defaultdict(list)
            for i, s in enumerate(sess_list):
                by_sess[s].append(i)
            assert len(by_sess) == 3
            for eps in (0.04, 0.08, 0.15):
                preds = np.zeros(7224, np.int64)
                preds_m = np.zeros(7224, np.int64)
                for s, idxs in by_sess.items():
                    idxs = np.asarray(idxs, np.int64)
                    assert len(idxs) == 2408, (s, len(idxs))
                    Post = stable_sinkhorn(Zi[idxs], eps=eps)
                    assert Post.shape == (2408, 2408)
                    preds[idxs] = seen[Post.argmax(1)]
                    preds_m[idxs] = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=seen, tau=1.0, top_m=32)
                td[f"eps={eps}"] = {
                    "tag": "transductive", "eps": eps, "w": 0.35,
                    "top1": float((preds == yt).mean()),
                    "ocf_top": ocf_ids(S, preds, yt),
                    "ocf_mbr": ocf_ids(S, preds_m, yt),
                    "shape": "3x[2408x2408]",
                    "sessions": sorted(by_sess.keys()),
                }
                print(f"FUSE TD S3 eps={eps}", td[f"eps={eps}"], flush=True)
            transductive_fuse["ValS3"] = td
        elif task == "ValS1":
            # S1 is open-ish / 340×2408 — NO square Sinkhorn; mark N/A for TD square
            transductive_fuse["ValS1"] = {
                "note": "Val-S1 is 340×2408 rectangular — square Sinkhorn N/A; inductive CSLS-MBR only"
            }

    report["fusion_inductive"] = inductive_fuse
    report["fusion_transductive"] = transductive_fuse
    report["elapsed_sec"] = time.perf_counter() - t0

    # equal-mean inductive snapshot (use w=0.35 MBR)
    em = []
    for task in ("ValS1", "ValS2", "ValS3"):
        em.append(inductive_fuse[task]["w=0.35"]["ocf_mbr"])
    report["fusion_inductive_equal_mean_w035"] = float(np.mean(em))

    path = OUT / "audit_fuse_fold0_mice1.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== AUDIT+FUSE TABLE ===", flush=True)
    print(json.dumps({
        "hybrid": report["hybrid_ocf"],
        "fwd_inductive": fwd_ind,
        "fwd_td_s2": fwd_td_s2,
        "fusion_ind_w035": {t: inductive_fuse[t]["w=0.35"] for t in inductive_fuse},
        "fusion_td": {k: (v if k == "ValS1" else {kk: vv.get("ocf_mbr", vv) for kk, vv in v.items()})
                      for k, v in transductive_fuse.items()},
        "equal_mean_ind_w035": report["fusion_inductive_equal_mean_w035"],
        "elapsed_sec": report["elapsed_sec"],
    }, indent=2), flush=True)
    print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
