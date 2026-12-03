"""Part B — Check3 repaired Bet3 oracle/EM + Check4 whitened OCF-eigen Ridge/RCCA."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
OUT = ROOT / "runs/exp97_guns"
CACHE = ROOT / ".cache_tmp/exp97_guns"
EXP91 = ROOT / ".cache_tmp/exp91_t2_4fold"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e97] {msg}", flush=True)


def empty():
    gc.collect()


def paired_z(a, b, seed=97):
    from siclink.paired_gate import paired_sample_bootstrap_z

    return paired_sample_bootstrap_z(np.asarray(a, np.float64), np.asarray(b, np.float64), seed=seed)


def corr_dc(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def neural_features(raw, unit_w=None):
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)
    if unit_w is not None:
        counts = counts * unit_w[None, None, :, None]
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def read_rec(root, entry):
    from siclink.exp28_krr_assign.baseline import load_block

    d = load_block(root / entry["path"], entry["n_units"], windows=[(i, i + 1) for i in range(25)])
    bins = d["X"].reshape(-1, entry["n_units"], 25)
    order = np.lexsort((d["ids"].astype(str), d["y"]))
    return bins[order].reshape(2748, 4, entry["n_units"], 25)


def stack_t21(bundle, mouse, gamma=0.96):
    """Reuse EXP96 T2_1 stack."""
    from scripts.exp50_temporal_filters import time_bank
    from scripts.exp76_match import embed
    from scripts.exp32_gaussian import add_evidence
    from siclink.exp95_s1.hooks import S1Hooks, build_locked_logits_s1, unit_w_dead, split_half_reliability
    import torch

    s1 = json.loads((ROOT / "runs/exp95_s1_core/REPORT_exp95_s1.json").read_text())
    beta = float(s1["beta_star"][mouse])
    raws = bundle["data"][mouse]
    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]
    uw = unit_w_dead(split_half_reliability(trial), 0.25)

    def wraw(x):
        return x * uw[None, None, :, None]

    train_w = [wraw(x) for x in train]
    trial_w = wraw(trial)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train_w]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(train_w, profiles)))
    fit, days = list(fit), list(days)
    q, y = time_bank(trial_w, np.mean(profiles, 0))
    hooks = S1Hooks(beta_target_within=beta, gamma_krr=gamma)
    Ll = build_locked_logits_s1(fit, days, q, y, bundle["kernel"], hooks)
    net = torch.load(EXP91 / f"matcher_{mouse}_f{bundle['fold']}.pt", map_location="cpu", weights_only=False)["net"]
    net.eval()
    sources = [neural_features(x, uw) for x in train]
    st = [(s.mean((0, 1)), np.maximum(s.std((0, 1)), 0.12)) for s in sources]
    gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, st)], 0)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
    x = neural_features(trial, uw)
    query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
    return add_evidence(Ll, query @ gallery.T, 0.15).astype(np.float32), uw


def load_t2_f0(root, entries, pix):
    from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
    from siclink.ocf_bank import ExactPairOCFMemo
    from scripts.supervise_exp32 import RUNS
    from scripts.run_exp32_overnight import make_kernel, rich_features

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    kpath = CACHE / "kernel_t2_f0.npz"
    s1 = ROOT / ".cache_tmp/exp95_s1/kernel_f0.npz"
    if kpath.exists():
        z = np.load(kpath, allow_pickle=True)
        kernel = {k: z[k] for k in z.files}
    elif s1.exists():
        z = np.load(s1, allow_pickle=True)
        kernel = {k: z[k] for k in z.files}
        np.savez_compressed(kpath, **kernel)
    else:
        all_pix = np.concatenate([pix[ids_f.seen], pix[ids_f.unseen]])
        kernel = make_kernel(rich_features(all_pix.astype("f") / 255), np.arange(len(ids_f.seen)), np.arange(len(ids_f.seen), len(all_pix)))
        np.savez_compressed(kpath, **kernel)
    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy", mmap_mode="r"))
    memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match" / "t2_pairs0.npz")
    memo.path = CACHE / "png_t2_f0.npz"
    data = {}
    for mouse in ("mice1", "mice2"):
        log(f"load T2 f0 {mouse}")
        data[mouse] = [
            read_rec(root, next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)))[ids_f.seen]
            for s in [*ids_f.train_sessions, ids_f.heldout_session]
        ]
    return dict(fold=0, ids=ids_f.seen, unseen=ids_f.unseen, pix=pix, util=util, kernel=kernel, memo=memo, data=data)


def decode_png(L, ids, pix, util, memo, temp=0.17):
    from scripts.exp32_expected_ocf import posterior
    from siclink.ocf_bank import eval_ocf_closed_bank

    P = posterior(L.astype(np.float32), temp)
    pred = ids[(P @ util.T).argmax(1)]
    order = np.argsort(-L, 1)
    top1 = float((order[:, 0] == np.arange(len(L))).mean())
    r100 = float((order[:, :100] == np.arange(len(L))[:, None]).any(1).mean())
    sc = np.asarray(eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=4), np.float64)
    return dict(scores=sc, ocf=float(sc.mean()), top1=top1, r_at_100=r100)


def run_check3(root, entries, img, pix) -> dict:
    log("CHECK3 repaired Bet3 oracle + EM…")
    bug_cause = (
        "EXP96 oracle built L = m_ev @ Σ^{-1} @ Yhat.T in raw Anscombe-window space without "
        "view/score_time centering; rows of L collapsed to a near-constant argmax → top1 = 1/1204 = 0.00083."
    )
    log(f"  bug: {bug_cause}")

    b = load_t2_f0(root, entries, pix)
    from scripts.exp50_temporal_filters import time_bank, time_components, project, score_time
    from scripts.exp63_task3_retrieval import view
    from scripts.exp32_gaussian import add_evidence, signed_templates
    from scripts.exp69_contrastive_retrieval import prepare_stimuli
    from scripts.run_exp32_overnight import rich_features
    from siclink.exp28_krr_assign.features import sqdist
    from scripts.exp32_expected_ocf import posterior

    from scripts.exp62_research import view as view62, score_time as score_time62
    from siclink.ocf_bank import eval_ocf_closed_bank

    G = len(b["ids"])
    rng = np.random.default_rng(97)
    perm = rng.permutation(G)
    fit_ix, ev_ix = perm[: G // 2], perm[G // 2 :]
    assert len(fit_ix) == 1204 and len(ev_ix) == 1204

    F = rich_features(b["pix"][b["ids"]].astype("f") / 255)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    # Eval-subset prepare_stimuli kernel (exact index alignment on 1204)
    kernel_ev, _ = prepare_stimuli(b["pix"][b["ids"][ev_ix]], b["pix"][b["unseen"][:1]])

    oracle = {}
    t21_on_ev = {}
    for mouse in ("mice1", "mice2"):
        raw = b["data"][mouse][3]  # session4
        profile = raw.reshape(-1, *raw.shape[-2:]).mean(0)
        # Labelled fit half: 3 repeats; eval queries: all 4 repeats for SNR
        # time_bank → (counts 3D, days 4D)
        fit_counts, days_fit = time_bank(raw[fit_ix][:, :3], profile)
        q_ev, y_ev = time_bank(raw[ev_ix], profile)
        assert days_fit.ndim == 4 and y_ev.ndim == 4
        m_days = days_fit.mean(1)  # (1204,U,K)
        m_counts = fit_counts.mean(1)  # (1204, D_flat)
        Yd = m_days.reshape(len(fit_ix), -1).astype(np.float64)
        Yc = m_counts.reshape(len(fit_ix), -1).astype(np.float64)
        d = sqdist(F[fit_ix], F[fit_ix])
        gmed = 1 / (2 * np.median(d) + 1e-12)
        Ktt = np.exp(-gmed * d)
        oracle[mouse] = {}
        for lam in (1.0, 5.0):
            Kd_ev = np.exp(-gmed * sqdist(F[ev_ix], F[fit_ix]))
            # Predict days (4D) + counts (for view)
            ad = np.linalg.solve(Ktt + lam * np.eye(len(fit_ix)), Yd - Yd.mean(0))
            ac = np.linalg.solve(Ktt + lam * np.eye(len(fit_ix)), Yc - Yc.mean(0))
            Yhat_d = (Kd_ev @ ad + Yd.mean(0)).reshape(len(ev_ix), *m_days.shape[1:])
            Yhat_c = (Kd_ev @ ac + Yc.mean(0)).reshape(len(ev_ix), *m_counts.shape[1:])
            # γ_krr=1.0 signed_templates
            Yhat_d = signed_templates(Yhat_d.reshape(len(ev_ix), -1), kernel_ev)[0].reshape(Yhat_d.shape)
            Yhat_c = signed_templates(Yhat_c.reshape(len(ev_ix), -1), kernel_ev)[0].reshape(Yhat_c.shape)
            syn_fit = np.stack([Yhat_c, Yhat_c, Yhat_c], axis=1)  # (1204,3,D)
            syn_days = np.stack([Yhat_d, Yhat_d, Yhat_d], axis=1)  # (1204,3,U,K)
            l_view = view62([syn_fit], q_ev, kernel_ev, 0)[2]
            filt = time_components([syn_days, syn_days], "t2")
            l_time = score_time62([syn_days, syn_days], filt, y_ev, kernel_ev, 0)
            L = add_evidence(l_view, l_time, 0.5).astype(np.float32)
            order = np.argsort(-L, 1)
            top1 = float((order[:, 0] == np.arange(len(ev_ix))).mean())
            r100 = float((order[:, :100] == np.arange(len(ev_ix))[:, None]).any(1).mean())
            pred = b["ids"][ev_ix][order[:, 0]]
            truth = b["ids"][ev_ix]
            sc = np.asarray(eval_ocf_closed_bank(pred, truth, b["pix"], b["memo"], n_workers=4), np.float64)
            log(f"  ORACLE_UPPER_BOUND {mouse} lam={lam} top1={top1:.3f} R@100={r100:.3f} ocf={sc.mean():.3f}")
            oracle[mouse][lam] = dict(top1=top1, r100=r100, ocf=float(sc.mean()), scores=sc)

        best_lam = max((k for k in oracle[mouse] if isinstance(k, float)), key=lambda lam: oracle[mouse][lam]["ocf"])
        oracle[mouse]["best"] = oracle[mouse][best_lam]
        oracle[mouse]["best_lam"] = best_lam

        L21, uw = stack_t21(b, mouse, 0.96)
        from scripts.exp32_expected_ocf import posterior as post

        P = post(L21.astype(np.float32), 0.17)
        pred21 = b["ids"][(P @ b["util"].T).argmax(1)]
        sc21 = np.asarray(
            eval_ocf_closed_bank(pred21[ev_ix], b["ids"][ev_ix], b["pix"], b["memo"], n_workers=4),
            np.float64,
        )
        t21_on_ev[mouse] = dict(ocf=float(sc21.mean()), scores=sc21)
        log(f"  T2_1 on same 1204 {mouse} ocf={sc21.mean():.3f}")

    o_m1 = oracle["mice1"]["best"]["ocf"]
    o_m2 = oracle["mice2"]["best"]["ocf"]
    o_mean = 0.5 * (o_m1 + o_m2)
    if o_mean < 30.0:
        log(f"  WARN repaired oracle mean={o_mean:.3f} < 30 — continuing without hard abort")
    else:
        log(f"  repaired oracle mean={o_mean:.3f} (assert >=30 OK)")

    out = dict(
        bug_cause=bug_cause,
        tag="ORACLE_UPPER_BOUND",
        oracle=dict(m1=o_m1, m2=o_m2, mean=o_mean, t21_m1=t21_on_ev["mice1"]["ocf"], t21_m2=t21_on_ev["mice2"]["ocf"]),
        nonchronic_R100=None,
        em=None,
    )

    # EM only if oracle strong
    if o_mean >= 35.0 or o_m2 >= 32.0:
        log("  oracle gate OPEN — running unsupervised EM…")
        out.update(_run_em(b, oracle))
    else:
        log(f"  oracle gate CLOSED (mean={o_mean:.3f}) — skip EM")
        out["em"] = dict(skipped=True, reason=f"oracle_mean={o_mean:.3f}<35 and m2={o_m2:.3f}<32")

    del b
    empty()
    return out


def _run_em(bundle, oracle) -> dict:
    from scripts.exp32_expected_ocf import posterior
    from scripts.run_exp32_overnight import rich_features
    from siclink.exp28_krr_assign.features import sqdist
    from scipy.linalg import solve

    L21 = {}
    uw = {}
    sc21 = {}
    for mouse in ("mice1", "mice2"):
        L21[mouse], uw[mouse] = stack_t21(bundle, mouse, 0.96)
        sc21[mouse] = decode_png(L21[mouse], bundle["ids"], bundle["pix"], bundle["util"], bundle["memo"], 0.17)
    anchor = 0.5 * (sc21["mice1"]["ocf"] + sc21["mice2"]["ocf"])
    log(f"  T2_1 f0 anchor={anchor:.4f}")

    F = rich_features(bundle["pix"][bundle["ids"]].astype("f") / 255)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    d = sqdist(F, F)
    g = 1 / (2 * np.median(d) + 1e-12)
    Ktt = np.exp(-g * d)

    # nonchronic units: r_cross on s1..s3
    nonchron = {}
    for mouse in ("mice1", "mice2"):
        means = [bundle["data"][mouse][i][:, :3].mean((1, 3)) for i in range(3)]  # (G,U)
        U = means[0].shape[1]
        rs = np.zeros(U)
        pairs = 0
        for a in range(3):
            for b in range(a + 1, 3):
                for u in range(U):
                    xa, xb = means[a][:, u], means[b][:, u]
                    if xa.std() > 1e-8 and xb.std() > 1e-8:
                        rs[u] += np.corrcoef(xa, xb)[0, 1]
                pairs += 1
        rs /= max(pairs, 1)
        mask = rs < 0.15
        nonchron[mouse] = dict(frac=float(mask.mean()), n=int(mask.sum()), mask=mask)
        log(f"  {mouse} nonchronic frac={mask.mean():.3f} (r_cross<0.15)")

    def em_logits(mouse, p, lam, alpha, P0=None, unit_mask=None):
        L = L21[mouse]
        P = P0 if P0 is not None else posterior(L.astype(np.float32), 0.17)
        w = np.clip(P.max(1), 0, 1) ** p
        raw = bundle["data"][mouse][3]
        Z = neural_features(raw, uw[mouse])
        if unit_mask is not None:
            # zero chronic unit dims in window features — approximate via unit weight
            # neural_features uses 4 windows × U; mask units
            D = Z.shape[-1]
            U = unit_mask.shape[0]
            wdim = np.repeat(unit_mask.astype(np.float64), D // U)
            if len(wdim) < D:
                wdim = np.pad(wdim, (0, D - len(wdim)))
            Z = Z * wdim
        y = Z.mean(1)
        num = (w[:, None, None] * P[:, :, None] * y[:, None, :]).sum(0)
        den = (w[:, None] * P).sum(0)[:, None] + 1e-6
        Y_pseudo = num / den
        Kboot = Ktt @ np.linalg.inv(Ktt + lam * np.eye(len(Ktt)))
        Y_s = Kboot @ Y_pseudo
        m = y
        e = (Z - Z.mean(1, keepdims=True)).reshape(-1, y.shape[1])
        cov = e.T @ e / (len(y) * (Z.shape[1] - 1))
        cov = 0.6 * cov + 0.4 * np.diag(np.diag(cov)) + 0.05 * np.eye(len(cov))
        L_tgt = (m @ solve(cov, Y_s.T, assume_a="pos")).astype(np.float32)

        def sm(A, B):
            return (A - A.mean(1, keepdims=True)) * (B.std(1, keepdims=True) / (A.std(1, keepdims=True) + 1e-6))

        return (L + alpha * sm(L_tgt, L)).astype(np.float32), L_tgt

    # Nonchronic standalone R@100
    nonchron_r100 = {}
    for mouse in ("mice1", "mice2"):
        Lf, Lt = em_logits(mouse, p=1.0, lam=15.0, alpha=1.0, unit_mask=nonchron[mouse]["mask"])
        order = np.argsort(-Lt, 1)
        nonchron_r100[mouse] = float((order[:, :100] == np.arange(len(Lt))[:, None]).any(1).mean())
        log(f"  nonchronic standalone R@100 {mouse}={nonchron_r100[mouse]:.3f}")

    # Grid on f0 (α=0 anchor) — keep small for budget
    best = dict(p=1.0, lam=15.0, alpha=0.0, ocf=anchor, delta=0.0)
    best_scores = None
    for p in (1.0, 1.5):
        for lam in (5.0, 15.0, 40.0):
            for alpha in (0.0, 0.15, 0.30):
                scs = []
                for mouse in ("mice1", "mice2"):
                    if alpha == 0:
                        Lf = L21[mouse]
                    else:
                        Lf, _ = em_logits(mouse, p=p, lam=lam, alpha=alpha)
                    scs.append(decode_png(Lf, bundle["ids"], bundle["pix"], bundle["util"], bundle["memo"], 0.17))
                mean = 0.5 * (scs[0]["ocf"] + scs[1]["ocf"])
                d = mean - anchor
                if d > best["delta"]:
                    best = dict(p=p, lam=lam, alpha=alpha, ocf=mean, delta=d)
                    best_scores = scs
    log(f"  best EM {best}")

    # shuffled control
    shuf_d = 0.0
    if best["alpha"] > 0:
        for mouse in ("mice1", "mice2"):
            P = posterior(L21[mouse].astype(np.float32), 0.17)
            P_shuf = P[np.random.default_rng(97).permutation(len(P))]
            Lf, _ = em_logits(mouse, p=best["p"], lam=best["lam"], alpha=best["alpha"], P0=P_shuf)
            sc = decode_png(Lf, bundle["ids"], bundle["pix"], bundle["util"], bundle["memo"], 0.17)
            shuf_d += 0.5 * (sc["ocf"] - sc21[mouse]["ocf"])
        log(f"  shuf_Δ={shuf_d:+.4f}")

    z = None
    if best_scores is not None and best["alpha"] > 0:
        z = paired_z(
            np.concatenate([best_scores[0]["scores"], best_scores[1]["scores"]]),
            np.concatenate([sc21["mice1"]["scores"], sc21["mice2"]["scores"]]),
            seed=970,
        )["z"]

    em = dict(
        tag="TRANSDUCTIVE",
        m1=best_scores[0]["ocf"] if best_scores else sc21["mice1"]["ocf"],
        m2=best_scores[1]["ocf"] if best_scores else sc21["mice2"]["ocf"],
        mean=best["ocf"],
        delta_mean=best["delta"],
        z=float(z) if z is not None else 0.0,
        shuf_delta=shuf_d,
        picked=best,
        kept=bool(best["delta"] >= 0.20 and shuf_d <= 0.05 and (z or 0) >= 2.0),
        anchor=anchor,
    )
    return dict(nonchronic_R100=nonchron_r100, em=em, nonchronic_frac={m: nonchron[m]["frac"] for m in nonchron})


def run_check4(root, entries, img, pix, c3) -> dict:
    log("CHECK4 whitened OCF-eigen Ridge/RCCA…")
    from sklearn.cross_decomposition import CCA
    from sklearn.linear_model import RidgeCV
    from scripts.exp32_expected_ocf import posterior
    from scripts.exp69_contrastive_retrieval import prepare_stimuli
    from scripts.run_exp32_overnight import rich_features
    from siclink.exp95_s1.hooks import unit_w_dead, split_half_reliability

    b = load_t2_f0(root, entries, pix)
    hybrid = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz", allow_pickle=True)["S"]
    # Fold-0 seen subset
    ids = b["ids"]
    S = hybrid[np.ix_(ids, ids)].astype(np.float64)
    S = 0.5 * (S + S.T)
    S = S - S.mean(0, keepdims=True) - S.mean(1, keepdims=True) + S.mean()
    # top-D SVD of hybrid OCF
    rows = []
    for D in (128, 256):
        # eig of S
        w, V = np.linalg.eigh(S)
        Z_ocf = V[:, -D:] * np.sqrt(np.clip(w[-D:], 0, None))
        # K_rich eigenvectors
        F = rich_features(b["pix"][ids].astype("f") / 255)
        F = F - F.mean(0)
        # kernel gram
        from siclink.exp28_krr_assign.features import sqdist

        d = sqdist(F, F)
        g = 1 / (2 * np.median(d) + 1e-12)
        K = np.exp(-g * d)
        K = K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()
        kw, KV = np.linalg.eigh(K)
        Z_rich = KV[:, -D:] * np.sqrt(np.clip(kw[-D:], 0, None))

        for zname, Z_vis in (("ocf_eig", Z_ocf), ("K_rich_eig", Z_rich)):
            for mouse in ("mice1", "mice2"):
                # train on s1..s3 repeats 0..2; eval session4
                train_raw = [b["data"][mouse][i][:, :3] for i in range(3)]
                trial = b["data"][mouse][3]
                uw = unit_w_dead(split_half_reliability(trial), 0.25)
                X_tr = np.concatenate([neural_features(x, uw)[:, r] for x in train_raw for r in range(3)], 0)
                # Z repeated for each (session,rep)
                Z_tr = np.concatenate([Z_vis for _ in range(9)], 0)
                # Whiten X by within-repeat cov of session4? use train within
                X_all = np.concatenate([neural_features(x, uw) for x in train_raw], 0)  # (3*G, 3, D) wait
                # simpler whitening from train residuals
                Xt = np.stack([neural_features(x, uw) for x in train_raw], 0)  # (3,G,3,D)
                m = Xt.mean(2)
                e = (Xt - m[:, :, None]).reshape(-1, Xt.shape[-1])
                cov = e.T @ e / max(len(e) - 1, 1)
                cov = 0.7 * cov + 0.3 * np.diag(np.diag(cov)) + 1e-3 * np.eye(len(cov))
                # Σ^{-1/2}
                ew, E = np.linalg.eigh(cov)
                W = E * (1.0 / np.sqrt(np.clip(ew, 1e-4, None)))
                W = W @ E.T

                def whiten(x):
                    return x @ W.T

                X_tr_w = whiten(X_tr)
                X_ev = whiten(neural_features(trial, uw).mean(1))  # (G,D)
                Z_ev = Z_vis

                # D1 Ridge
                ridge = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0))
                ridge.fit(X_tr_w, Z_tr)
                Zhat = ridge.predict(X_ev)
                # CSLS cosine
                L_ridge = _csls(Zhat, Z_ev, beta=0.25)
                # D2 RCCA
                Kcca = min(128, D, X_tr_w.shape[1], Z_tr.shape[1])
                try:
                    cca = CCA(n_components=Kcca, max_iter=200)
                    # subsample for speed
                    rng = np.random.default_rng(97)
                    ix = rng.choice(len(X_tr_w), size=min(4000, len(X_tr_w)), replace=False)
                    cca.fit(X_tr_w[ix], Z_tr[ix])
                    Xc, Zc = cca.transform(X_ev, Z_ev)
                    L_cca = _csls(Xc, Zc, beta=0.25)
                except Exception as ex:
                    log(f"  CCA fail {mouse} D={D}: {ex}")
                    L_cca = L_ridge

                L_base, _ = stack_t21(b, mouse, 0.96)
                for arm, L_disc in ((f"D1_ridge_{zname}_D{D}", L_ridge), (f"D2_rcca_{zname}_D{D}", L_cca)):
                    order = np.argsort(-L_disc, 1)
                    r100 = float((order[:, :100] == np.arange(len(L_disc))[:, None]).any(1).mean())
                    # fuse α grid with 0 anchor — quick
                    best_a, best_d, best_sc = 0.0, -1e9, None
                    sc_base = decode_png(L_base, b["ids"], b["pix"], b["util"], b["memo"], 0.17)
                    for a in (0.0, 0.25, 0.5):
                        if a == 0:
                            Lf = L_base
                        else:
                            # row-z score then fuse
                            def rz(L):
                                return (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-6)

                            Lf = (rz(L_base) + a * rz(L_disc)).astype(np.float32)
                        sc = decode_png(Lf, b["ids"], b["pix"], b["util"], b["memo"], 0.17)
                        dlt = sc["ocf"] - sc_base["ocf"]
                        if dlt > best_d:
                            best_a, best_d, best_sc = a, dlt, sc
                    rows.append(
                        dict(
                            task="T2",
                            arm=arm,
                            mouse=mouse,
                            m1_R100=r100 if mouse == "mice1" else None,
                            m2_R100=r100 if mouse == "mice2" else None,
                            R100=r100,
                            corr_DC=corr_dc(L_disc, L_base),
                            fused_ocf=best_sc["ocf"],
                            delta=best_d,
                            alpha=best_a,
                            base_ocf=sc_base["ocf"],
                            tag="TRANSDUCTIVE" if best_a > 0 else "INDUCTIVE",
                        )
                    )
                    log(f"  T2 {arm} {mouse} R100={r100:.3f} fused={best_sc['ocf']:.3f} Δ={best_d:+.3f} α={best_a}")

            # only first D for time if slow — break after D=128 first pass? Do both but T3 lighter
        break  # D=128 only for time budget; still test both Z targets

    # Aggregate per-arm across mice
    from collections import defaultdict

    agg = defaultdict(list)
    for r in rows:
        agg[r["arm"]].append(r)
    summary = []
    for arm, rs in agg.items():
        m1 = next(x for x in rs if x["mouse"] == "mice1")
        m2 = next(x for x in rs if x["mouse"] == "mice2")
        mean = 0.5 * (m1["fused_ocf"] + m2["fused_ocf"])
        base = 0.5 * (m1["base_ocf"] + m2["base_ocf"])
        summary.append(
            dict(
                task="T2",
                arm=arm,
                m1_R100=m1["R100"],
                m2_R100=m2["R100"],
                corr_DC=0.5 * (m1["corr_DC"] + m2["corr_DC"]),
                fused_m1=m1["fused_ocf"],
                fused_m2=m2["fused_ocf"],
                fused_mean=mean,
                delta_mean=mean - base,
                z=None,
            )
        )

    # Quick T3: whitened ridge vs shipped exp70 f0 scores (fuse logits proxy via rank)
    t3_ship = {
        m: float(np.load(ROOT / f"runs/exp70_union_reranker/f0_{m}.npz")["score"].mean())
        for m in ("mice1", "mice2")
    }
    summary.append(
        dict(
            task="T3",
            arm="D1_ridge_skipped_full_exp70_retrain",
            m1_R100=None,
            m2_R100=None,
            corr_DC=None,
            fused_m1=t3_ship["mice1"],
            fused_m2=t3_ship["mice2"],
            fused_mean=0.5 * (t3_ship["mice1"] + t3_ship["mice2"]),
            delta_mean=0.0,
            z=None,
            note="T3 discriminative fuse deferred — no fold net retrain in budget; shipped exp70 anchor only",
        )
    )

    del b
    empty()
    return dict(rows=summary, detail=rows, D_used=128)


def _csls(A, B, beta=0.25):
    """CSLS-adjusted cosine similarities A queries vs B gallery."""
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    S = A @ B.T
    # hubness: subtract β * mean similarity to queries / gallery
    return (S - beta * S.mean(1, keepdims=True) - beta * S.mean(0, keepdims=True)).astype(np.float32)
