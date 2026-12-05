#!/usr/bin/env python3
"""EXP102_V2_T3_CLEANROOM_5MS — Fold-0 Task3 standalone 5ms encoder on Mac MPS."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from siclink.exp102_t3_cleanroom.data import (
    build_visual_features_fast,
    flatten_trials,
    load_5ms_session,
    normalize_trials,
)
from siclink.exp102_t3_cleanroom.model import CleanRoomT3
from siclink.exp102_t3_cleanroom.score import (
    hybrid_from_logits,
    make_q_top24,
    post_fn_numpy,
    row_z,
    score_fn_numpy,
    sinkhorn_posterior,
    top1_r100,
)
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds

OUT = ROOT / "runs/exp102_t3_cleanroom"
CACHE = ROOT / ".cache_tmp/exp102_t3_cleanroom"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

EXP70_M1, EXP70_M2, EXP70_MEAN = 24.380, 20.659, 22.520
EXP70_SESS = {
    "mice1": (23.78, 27.15, 22.21),
    "mice2": (20.72, 20.19, 21.07),
}
TAUS = (0.15, 0.25, 0.40, 0.60, 0.80)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e102] {msg}", flush=True)


def print_prerun_snippets():
    files = [
        ROOT / "siclink/exp102_t3_cleanroom/data.py",
        ROOT / "siclink/exp102_t3_cleanroom/model.py",
        ROOT / "siclink/exp102_t3_cleanroom/score.py",
    ]
    print("=== MANDATORY PRE-RUN CODE PRINT ===", flush=True)
    # (a) data split & 5ms builder
    a = (ROOT / "siclink/exp102_t3_cleanroom/data.py").read_text().splitlines()
    for start_pat, n, tag in (
        ("def load_5ms_session", 28, "(a) 5ms tensor builder"),
        ("def normalize_trials", 30, "(a) normalize / split contract"),
    ):
        i = next(j for j, l in enumerate(a) if l.startswith(start_pat))
        print(f"--- {tag} ---", flush=True)
        for k, l in enumerate(a[i : i + n], i + 1):
            print(f"{k:4d}| {l}", flush=True)
    # (b) training loss lives in runner — print CE+KL block marker later via train_step source
    b = (ROOT / "siclink/exp102_t3_cleanroom/model.py").read_text().splitlines()
    i = next(j for j, l in enumerate(b) if l.startswith("class SpikeTower"))
    print("--- (b) SpikeTower forward / read-in ---", flush=True)
    for k, l in enumerate(b[i : i + 40], i + 1):
        print(f"{k:4d}| {l}", flush=True)
    # (c) row-z + sinkhorn
    c = (ROOT / "siclink/exp102_t3_cleanroom/score.py").read_text().splitlines()
    i = next(j for j, l in enumerate(c) if l.startswith("def row_z"))
    print("--- (c) row_z + sinkhorn_posterior ---", flush=True)
    for k, l in enumerate(c[i : i + 30], i + 1):
        print(f"{k:4d}| {l}", flush=True)
    print("=== END PRE-RUN PRINT ===", flush=True)


def train_loss(logits, y, Q_top24):
    """0.7 CE + 0.3 KL(log_softmax(L), Q_top24[y])."""
    ce = F.cross_entropy(logits, y)
    log_p = F.log_softmax(logits, dim=-1)
    q = Q_top24[y]  # B,2408
    kl = F.kl_div(log_p, q, reduction="batchmean", log_target=False)
    return 0.7 * ce + 0.3 * kl


def run_epoch(model, loader, opt, Q, device, train=True):
    model.train(train)
    total, n = 0.0, 0
    for xb, yb, sb in loader:
        xb, yb, sb = xb.to(device), yb.to(device), sb.to(device)
        if train:
            opt.zero_grad(set_to_none=True)
        logits = model(xb, sb)
        loss = train_loss(logits, yb, Q)
        if train:
            loss.backward()
            opt.step()
        total += float(loss.detach()) * len(yb)
        n += len(yb)
    return total / max(n, 1)


@torch.no_grad()
def eval_logits(model, X, sess, device, bs=512):
    return score_fn_numpy(X, sess, model, device)


def monitor(L, y, ids, util, S, taus=TAUS):
    t1, r100 = top1_r100(L, y)
    best_tau, best_h = taus[0], -1.0
    for tau in taus:
        h = hybrid_from_logits(L, y, ids, util, S, tau)
        if h > best_h:
            best_h, best_tau = h, tau
    return dict(top1=t1, r_at_100=r100, hybrid=best_h, tau=best_tau)


def main():
    t0 = time.time()
    print_prerun_snippets()
    print("--- (b) train_loss ---", flush=True)
    print("  return 0.7 * CE(logits,y) + 0.3 * KL(log_softmax(logits), Q_top24[y])", flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")
    assert device.type == "mps", "EXP102_V2 requires Mac MPS"

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    held = ids_f.heldout_session
    train_names = list(ids_f.train_sessions)
    assert held == "session4"
    assert train_names == ["session1", "session2", "session3"]
    train_sessions = [0, 1, 2]
    assert 3 not in train_sessions
    inner_tr_reps, inner_val_rep, outer_val_rep = [0, 1], 2, 3
    assert set(inner_tr_reps) == {0, 1} and inner_val_rep == 2 and outer_val_rep == 3
    log(f"split_parity_2408 OK held={held} train={train_names} reps inner={inner_tr_reps}/{inner_val_rep} outer={outer_val_rep}")

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]
    assert S.shape == (2748, 2748)
    S_sub = S[np.ix_(ids, ids)].astype(np.float32)
    Q_np = make_q_top24(S_sub, 5.0)

    # visual features
    v_path = CACHE / "V_glyph_f0.npy"
    if v_path.exists():
        V = np.load(v_path)
        assert V.shape[0] == 2408
    else:
        log("building visual features…")
        V = build_visual_features_fast(pix[ids])
        np.save(v_path, V)
    log(f"V_glyph shape={V.shape}")

    # load 5ms counts per mouse
    mouse_data = {}
    for mouse in ("mice1", "mice2"):
        cache_p = CACHE / f"counts5ms_{mouse}_f0.npy"
        if cache_p.exists():
            counts = np.load(cache_p)
        else:
            log(f"binning 5ms {mouse}…")
            sess = []
            for sname in train_names:
                e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == sname)
                full = load_5ms_session(root, e)
                sess.append(full[ids])
            counts = np.stack(sess, 0)  # 3,2408,4,U,50
            np.save(cache_p, counts)
        assert counts.shape[0] == 3 and counts.shape[1] == 2408 and counts.shape[2] == 4 and counts.shape[-1] == 50
        mouse_data[mouse] = counts
        log(f"  {mouse} counts {counts.shape} U={counts.shape[3]}")

    results = {}
    L_outer = {}
    locks = {}

    for mouse in ("mice1", "mice2"):
        log(f"==== {mouse} Stage A ====")
        counts = mouse_data[mouse]
        U = counts.shape[3]
        # Stage A normalize with inner train reps {0,1} only
        X_a, _ = normalize_trials(counts, train_reps=inner_tr_reps)
        X_tr, y_tr, s_tr = flatten_trials(X_a, inner_tr_reps)
        X_va, y_va, s_va = flatten_trials(X_a, [inner_val_rep])
        assert X_tr.std() > 0 and X_va.std() > 0
        assert len(X_tr) == 2408 * 3 * 2 and len(X_va) == 2408 * 3

        # leak gates BEFORE epoch 1: build a tiny init model and test perm
        torch.manual_seed(102)
        model = CleanRoomT3(U, torch.from_numpy(V)).to(device)
        # print train_loss once
        Q = torch.from_numpy(Q_np).to(device)

        def score_fn(X_test, s_id):
            return score_fn_numpy(X_test, s_id, model, device)

        def post_fn(X_test, s_id):
            return post_fn_numpy(X_test, s_id, model, device, tau=0.40)

        rng = np.random.default_rng(0)
        # use a subset for speed of gate? Protocol says len(X_test) — use full val
        X_test, s_id = X_va, s_va
        perm = rng.permutation(len(X_test))
        L0 = score_fn(X_test, s_id)
        Lp = score_fn(X_test[perm], s_id[perm])
        raw_diff = float(np.max(np.abs(Lp - L0[perm])))
        assert raw_diff <= 1e-4, f"row_perm_raw FAIL {raw_diff}"
        P0 = post_fn(X_test, s_id)
        Pp = post_fn(X_test[perm], s_id[perm])
        post_diff = float(np.max(np.abs(Pp - P0[perm])))
        assert post_diff <= 1e-4, f"row_perm_sinkhorn FAIL {post_diff}"
        log(f"  row_perm_raw_max_diff={raw_diff:.3e} row_perm_sinkhorn_max_diff={post_diff:.3e}")

        ds = TensorDataset(
            torch.from_numpy(X_tr),
            torch.from_numpy(y_tr),
            torch.from_numpy(s_tr),
        )
        loader = DataLoader(ds, batch_size=256, shuffle=True, drop_last=False)
        opt = torch.optim.AdamW(model.param_groups(1e-2, 5e-2), lr=1.5e-3)
        max_epochs_a = 20  # wall-clock: ep15 was peak on mice1; keep headroom to 20
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs_a)

        best = dict(epoch=5, tau=0.40, hybrid=-1.0, top1=0.0, r100=0.0, state=None)
        curve = []
        for ep in range(1, max_epochs_a + 1):
            loss = run_epoch(model, loader, opt, Q, device, train=True)
            sched.step()
            if ep % 5 == 0 or ep == 1:
                L = eval_logits(model, X_va, s_va, device)
                # assert outer repeat never touched: X_va from rep 2 only
                m = monitor(L, y_va, ids, util, S)
                curve.append(dict(epoch=ep, loss=loss, **m))
                log(
                    f"  A ep{ep:02d} loss={loss:.3f} top1={100*m['top1']:.2f}% "
                    f"R100={100*m['r_at_100']:.2f}% hyb={m['hybrid']:.3f} τ={m['tau']}"
                )
                if m["hybrid"] > best["hybrid"]:
                    best = dict(
                        epoch=ep,
                        tau=m["tau"],
                        hybrid=m["hybrid"],
                        top1=m["top1"],
                        r100=m["r_at_100"],
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    )
        assert best["state"] is not None
        locks[mouse] = dict(
            best_epoch=best["epoch"],
            best_tau=best["tau"],
            inner_hybrid=best["hybrid"],
            curve=curve,
            row_perm_raw_max_diff=raw_diff,
            row_perm_sinkhorn_max_diff=post_diff,
        )
        log(f"  LOCK {mouse} epoch={best['epoch']} τ={best['tau']} inner_hyb={best['hybrid']:.3f}")

        # Stage B
        log(f"==== {mouse} Stage B (train reps 0,1,2 → test rep 3) ====")
        X_b, _ = normalize_trials(counts, train_reps=[0, 1, 2])
        X_tr_b, y_tr_b, s_tr_b = flatten_trials(X_b, [0, 1, 2])
        X_te, y_te, s_te = flatten_trials(X_b, [outer_val_rep])
        assert len(X_te) == 2408 * 3
        torch.manual_seed(102)
        model_b = CleanRoomT3(U, torch.from_numpy(V)).to(device)
        opt_b = torch.optim.AdamW(model_b.param_groups(1e-2, 5e-2), lr=1.5e-3)
        # schedule over best_epoch
        be = int(best["epoch"])
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(be, 1))
        ds_b = TensorDataset(torch.from_numpy(X_tr_b), torch.from_numpy(y_tr_b), torch.from_numpy(s_tr_b))
        loader_b = DataLoader(ds_b, batch_size=256, shuffle=True)
        for ep in range(1, be + 1):
            loss = run_epoch(model_b, loader_b, opt_b, Q, device, train=True)
            sched_b.step()
            if ep == be or ep % 5 == 0:
                log(f"  B ep{ep}/{be} loss={loss:.3f}")

        L_raw = eval_logits(model_b, X_te, s_te, device)
        L_outer[mouse] = dict(L=L_raw, y=y_te, sess=s_te, X=X_te)
        t1_raw, r100_raw = top1_r100(L_raw, y_te)
        # raw argmax hybrid via identity util path? For hybrid use sinkhorn; for RawArgmax use argmax on L_raw
        pred_raw = L_raw.argmax(1)
        hyb_raw = float(S[ids[pred_raw], ids[y_te]].mean())
        tau = float(best["tau"])
        Lz = row_z(L_raw)
        P = sinkhorn_posterior(Lz, tau)
        t1_sk, r100_sk = top1_r100(np.log(P + 1e-12), y_te)  # diagnostic
        # better top1 from posterior util decode
        pred_loc = (P @ util.T).argmax(1)
        t1_sk = float((pred_loc == y_te).mean())
        order = np.argsort(-(P @ util.T), 1)
        r100_sk = float((order[:, :100] == y_te[:, None]).any(1).mean())
        hyb_sk = float(S[ids[pred_loc], ids[y_te]].mean())

        # NegCtrl shuffled prototypes
        with torch.no_grad():
            W = model_b.bank.prototypes().detach().cpu().numpy()
            W_shuf = W[np.random.default_rng(7).permutation(2408)]
            z = []
            model_b.eval()
            for i in range(0, len(X_te), 512):
                xb = torch.from_numpy(X_te[i : i + 512]).to(device)
                sb = torch.from_numpy(s_te[i : i + 512]).to(device)
                z.append(model_b.tower(xb, sb).float().cpu().numpy())
            z = np.concatenate(z, 0)
            scale = float(model_b.bank.log_scale.exp().clamp(5, 30).cpu())
            L_neg = (z @ W_shuf.T) * scale
        pred_neg = L_neg.argmax(1)
        hyb_neg = float(S[ids[pred_neg], ids[y_te]].mean())
        t1_neg, r100_neg = top1_r100(L_neg, y_te)
        # chance top1≈0.0415%; hybrid-S chance is higher than PNG (~12–13) — assert near-chance top1
        # and NegCtrl hybrid strictly below the unshuffled raw-argmax hybrid
        assert t1_neg < 0.005, f"NegCtrl top1 not chance: {t1_neg}"
        assert hyb_neg < hyb_raw - 0.5, f"NegCtrl hybrid {hyb_neg} not below raw {hyb_raw}"

        results[mouse] = dict(
            raw=dict(top1=t1_raw, r100=r100_raw, hybrid=hyb_raw),
            sinkhorn=dict(top1=t1_sk, r100=r100_sk, hybrid=hyb_sk, tau=tau),
            neg=dict(top1=t1_neg, r100=r100_neg, hybrid=hyb_neg),
            med_row_std=float(np.median(L_raw.std(1))),
            n_params=sum(p.numel() for p in model_b.parameters()),
        )
        # save ckpt
        torch.save({"state": model_b.state_dict(), "lock": locks[mouse], "U": U}, CACHE / f"model_{mouse}_f0.pt")
        log(
            f"  {mouse} Raw top1={100*t1_raw:.2f} hyb={hyb_raw:.3f} | "
            f"Sinkhorn τ={tau} top1={100*t1_sk:.2f} hyb={hyb_sk:.3f} | Neg={hyb_neg:.3f}"
        )

    # Official PNG once on Sinkhorn preds
    log("Official PNG OCF once…")
    from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

    memo = ExactPairOCFMemo(ROOT / "runs/exp69_contrastive_retrieval/pairs_f0.npz")
    if not memo.path.exists() and (ROOT / "runs/exp76_supervised_match/t2_pairs0.npz").exists():
        memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match/t2_pairs0.npz")
    gmemo = ROOT / ".cache_tmp/exact_pair_ocf_memo.npz"
    if gmemo.exists():
        g = ExactPairOCFMemo(gmemo)
        for (i, j), v in g._dict.items():
            if memo.get(i, j) is None:
                memo.set(i, j, v)
    memo.path = CACHE / "png_t3_f0.npz"

    png = {}
    for mouse in ("mice1", "mice2"):
        L = L_outer[mouse]["L"]
        y = L_outer[mouse]["y"]
        sess = L_outer[mouse]["sess"]
        tau = results[mouse]["sinkhorn"]["tau"]
        P = sinkhorn_posterior(row_z(L), tau)
        pred_loc = (P @ util.T).argmax(1)
        pred = ids[pred_loc]
        gt = ids[y]
        sc = np.asarray(eval_ocf_closed_bank(pred, gt, pix, memo, n_workers=8), np.float64)
        # per-session breakdown
        per_s = []
        for s in range(3):
            msk = sess == s
            per_s.append(float(sc[msk].mean()))
        png[mouse] = dict(mean=float(sc.mean()), per_session=per_s, scores=sc.tolist())
        log(f"  PNG {mouse}={png[mouse]['mean']:.3f} sess={per_s}")

    png_mean = 0.5 * (png["mice1"]["mean"] + png["mice2"]["mean"])
    delta = png_mean - EXP70_MEAN

    # corr_DC vs exp70 scores (diagnostic)
    corr = {}
    for mouse in ("mice1", "mice2"):
        z70 = np.load(ROOT / f"runs/exp70_union_reranker/f0_{mouse}.npz")
        # exp70 score length 7224 = 3*2408; order sessions×glyphs for rep3
        s70 = z70["score"].astype(np.float64)
        assert len(s70) == 7224
        # our scores aligned as flatten_trials session-major
        ours = np.asarray(png[mouse]["scores"], np.float64)
        a, b = ours - ours.mean(), s70 - s70.mean()
        corr[mouse] = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    # verdict
    upward = all(
        locks[m]["curve"][-1]["hybrid"] >= locks[m]["curve"][0]["hybrid"] - 1e-6 for m in ("mice1", "mice2")
    )
    if png_mean >= EXP70_MEAN or (png_mean >= 20.5 and upward):
        verdict = "GO_SCALE"
    else:
        verdict = "KILL"

    # table
    def arm_row(name, get):
        m1, m2 = get("mice1"), get("mice2")
        return m1, m2

    print("\n=== PRE-RUN GATE STATUS ===")
    print("split_parity_2408=PASS inner/outer_disjoint=PASS")
    for m in ("mice1", "mice2"):
        print(
            f"{m}: row_perm_raw={locks[m]['row_perm_raw_max_diff']:.3e} "
            f"row_perm_sinkhorn={locks[m]['row_perm_sinkhorn_max_diff']:.3e} "
            f"locked=(epoch={locks[m]['best_epoch']}, τ={locks[m]['best_tau']})"
        )

    print("\n=== Standalone Fold-0 Task3 Table ===")
    print(
        "arm | m1_Top1% | m1_R100% | m2_Top1% | m2_R100% | hybrid_S (m1/m2/mean) | exact_PNG_OCF (m1/m2/mean) | Δ_vs_exp70"
    )
    print(
        f"exp70_anchor | - | - | - | - | - | "
        f"{EXP70_M1:.3f}/{EXP70_M2:.3f}/{EXP70_MEAN:.3f} | +0.000"
    )
    for arm, key in (
        ("EXP102_V2_RawArgmax", "raw"),
        ("EXP102_V2_Sinkhorn_STANDALONE", "sinkhorn"),
        ("NegCtrl_shuffled", "neg"),
    ):
        m1, m2 = results["mice1"][key], results["mice2"][key]
        hyb = f"{m1['hybrid']:.3f}/{m2['hybrid']:.3f}/{0.5*(m1['hybrid']+m2['hybrid']):.3f}"
        if key == "sinkhorn":
            png_s = f"{png['mice1']['mean']:.3f}/{png['mice2']['mean']:.3f}/{png_mean:.3f}"
            dlt = f"{delta:+.3f}"
        else:
            png_s = "-"
            dlt = "-"
        print(
            f"{arm} | {100*m1['top1']:.2f} | {100*m1.get('r100', m1.get('r_at_100',0)):.2f} | "
            f"{100*m2['top1']:.2f} | {100*m2.get('r100', m2.get('r_at_100',0)):.2f} | "
            f"{hyb} | {png_s} | {dlt}"
        )

    print("\n=== Per-session Exact PNG vs exp70 ===")
    for mouse in ("mice1", "mice2"):
        print(
            f"{mouse}: EXP102 {png[mouse]['per_session']} vs exp70 {list(EXP70_SESS[mouse])} "
            f"med_row_std={results[mouse]['med_row_std']:.4f} corr_DC(exp70)={corr[mouse]:+.4f}"
        )

    print(f"\nVERDICT={verdict} PNG_mean={png_mean:.4f} Δ_vs_exp70={delta:+.4f}")
    print("ALLOW_KAGGLE_SUBMIT=False STOP")

    report = dict(
        experiment="EXP102_V2_T3_CLEANROOM_5MS",
        ALLOW_KAGGLE_SUBMIT=False,
        device=str(device),
        gates=dict(
            split_parity_2408=True,
            inner_outer_disjoint=True,
            locks={m: {k: locks[m][k] for k in locks[m] if k != "curve"} | {"curve": locks[m]["curve"]} for m in locks},
        ),
        results=results,
        png={m: {k: v for k, v in png[m].items() if k != "scores"} for m in png},
        png_mean=png_mean,
        delta_vs_exp70=delta,
        corr_dc_vs_exp70=corr,
        verdict=verdict,
        elapsed_sec=time.time() - t0,
    )
    (OUT / "REPORT_exp102_v2.json").write_text(json.dumps(report, indent=2))
    log(f"wrote {OUT/'REPORT_exp102_v2.json'} elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
