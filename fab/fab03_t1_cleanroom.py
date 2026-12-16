"""FAB-03: clean-room Task 1 bank discovery with the refitted `Shipped + 1.5 * CNN` scorer.

Local only. No Kaggle submission, no submission zip, no archived predictions, no GPL data.

    python -B -m fab.fab03_t1_cleanroom rect      # shipped evidence on 300 + M candidates (CPU)
    python -B -m fab.fab03_t1_cleanroom cnn       # CNN evidence (needs the refit checkpoints, MPS)
    python -B -m fab.fab03_t1_cleanroom gates     # parity, invariance and licence gates
    python -B -m fab.fab03_t1_cleanroom discover  # slack-row Sinkhorn discovery of the 40 orphans
    python -B -m fab.fab03_t1_cleanroom verify    # label-free diagnostics, predictions, report
"""
from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

import fab.cleanroom as guard
from fab import fab03_render as R
from fab import fab03_shipped as S

OUT = Path("runs/fab03_t1_cleanroom")
NAMES = ("R20", "R10a", "R10b")
W_CNN = 1.5
TAU = (0.16, 0.12)                    # shipped per-mouse temperature
N_LOCK, N_ORPHAN = 300, 40
SEED = 22830


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rowz(x):
    return (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)


def fuse(base, cnn, w=W_CNN):
    """FAB-02 fusion: CNN evidence standardised per query row, scaled to the row spread of the base."""
    base = base.astype(np.float64)
    return base + w * rowz(cnn.astype(np.float64)) * base.std(-1, keepdims=True)


# ───────────────────────── banks ─────────────────────────
def locked300():
    """The 300 identified unseen glyphs (MIT table), in the column order of the shipped bank."""
    gen = json.loads((OUT / "generator.json").read_text())
    cand = list(json.loads(Path("submissions/exp79_task1_raster/LOCK.json").read_text())["candidate_characters"])
    assert set(cand[:N_LOCK]) == set(gen["unseen_chars"]) and cand[N_LOCK:] == list(gen["tail40_chars"])
    rank = {c: i for i, c in enumerate(R.table())}
    gray = np.load(OUT / "level1_gray.npy")
    return cand[:N_LOCK], gray[[rank[c] for c in cand[:N_LOCK]]], cand[N_LOCK:], gray[[rank[c] for c in cand[N_LOCK:]]]


def universe():
    chars, gray, _, _ = locked300()
    with np.load(OUT / "pool.npz") as z:
        pool, pool_gray = [str(c) for c in z["chars"]], z["gray"]
    assert not set(pool) & set(R.table())
    return chars + pool, np.concatenate([gray, pool_gray])


# ───────────────────────── evidence ─────────────────────────
def stage_rect():
    chars, gray = universe()
    fused, base = S.shipped(R.binarize(gray), NAMES, refine=False)
    np.savez(OUT / "ship_rect.npz", **{n: fused[n] for n in NAMES})
    log(f"shipped evidence on {len(chars)} candidates: {fused['R20'].shape}")


def stage_cnn():
    from fab.fab03_cnn import Ensemble
    chars, gray = universe()
    _, _, tail, tail_gray = locked300()
    _, pub, hires = S.cand_bank()
    out = {k: {n: [] for n in NAMES} for k in ("rect", "cand", "tail")}
    perm = np.stack([np.random.default_rng(SEED + b).permutation(340) for b in range(8)])
    err, fit = 0.0, {}
    for mi, m in enumerate(S.MICE):
        ens = Ensemble(m)
        fit[m] = dict(kappa=ens.pack["kappa"], train_fit_r=ens.fit)
        banks = dict(rect=ens.templates(gray), cand=ens.templates(hires), tail=ens.templates(tail_gray))
        for k, t in banks.items():
            for n in NAMES:
                out[k][n].append(ens.ll(t, n))
        moved = ens.ll(banks["cand"], "R20", perm[4 * mi:4 * mi + 4])
        err = max(err, max(float(np.abs(moved[s] - out["cand"]["R20"][-1][s][perm[4 * mi + s]]).max()) for s in range(4)))
        z = __import__("fab.fab03_cnn", fromlist=["x"]).test_trials(m)
        fit[m]["test_z_mean_abs"] = float(np.abs(z.mean((1, 2))).mean())
        fit[m]["test_z_sd"] = float(z.std((1, 2)).mean())
        log(f"CNN {m}: {fit[m]}")
        del ens
    for k in out:
        np.savez(OUT / f"cnn_{k}.npz", **{n: np.concatenate(out[k][n]).astype(np.float32) for n in NAMES})
    (OUT / "cnn.json").write_text(json.dumps(dict(row_perm_err_cnn=err, fit=fit), indent=1))
    log(f"CNN evidence saved; row-permutation error {err:.2e}")


def load(kind):
    with np.load(OUT / f"{kind}.npz") as z:
        return {n: z[n].astype(np.float64) for n in NAMES}


# ───────────────────────── solver ─────────────────────────
def slack_sinkhorn(logits, n_lock, n_orphan, tau, iters=400):
    """Known-locked slack-row transport plan for one block.

    Rows: the queries (mass 1 each) plus one slack row of mass M - n_orphan that may only feed
    the M pool columns (-inf on the locked columns, 0 on the pool). Columns: mass 1 everywhere.
    A pool column therefore keeps query mass only if queries out-bid the slack row for it; the
    locked columns must be explained by queries. Returns the query rows of the plan."""
    Q, N = logits.shape
    M = N - n_lock
    assert Q == n_lock + n_orphan and M >= n_orphan
    x = logits - logits.mean(1, keepdims=True)
    x = x - x.mean(0)
    logk = x / max(float(np.median(x.std(1))) * tau, 1e-5)
    logr = np.zeros(Q)
    if M > n_orphan:
        logk = np.vstack([logk, np.r_[np.full(n_lock, -np.inf), np.zeros(M)]])
        logr = np.r_[logr, np.log(M - n_orphan)]
    f, g = np.zeros(len(logk)), np.zeros(N)
    for _ in range(iters):
        f = logr - logsumexp(logk + g, axis=1)
        g = -logsumexp(logk + f[:, None], axis=0)
    plan = np.exp(logk + f[:, None] + g)
    assert np.abs(plan.sum(0) - 1).max() < 1e-6 and np.abs(plan.sum(1) - np.exp(logr)).max() < 2e-2, np.abs(plan.sum(1) - np.exp(logr)).max()
    return plan[:Q]


def hungarian(x):
    return linear_sum_assignment(x, maximize=True)[1]


def discover(logits, n_lock=N_LOCK, n_orphan=N_ORPHAN, taus=None):
    """300 + M -> 300 + 2*n_orphan -> 300 + n_orphan by pooled slack-row activation, then the chain fixed point.
    `logits` is (blocks, 340, n_lock + M); returns pool indices (0..M-1) of the chosen orphans."""
    B, Q, N = logits.shape
    M = N - n_lock
    taus = [TAU[0]] * B if taus is None else taus
    keep = np.arange(M)
    for size in (2 * n_orphan, n_orphan):
        cols = np.r_[np.arange(n_lock), n_lock + keep]
        act = sum(slack_sinkhorn(logits[b][:, cols], n_lock, n_orphan, taus[b])[:, n_lock:].sum(0) for b in range(B))
        keep = np.sort(keep[np.argsort(-act, kind="stable")[:size]])
    first, z = keep.copy(), rowz(logits)
    for rounds in range(1, 13):
        cols = np.r_[np.arange(n_lock), n_lock + keep]
        chain = np.zeros((n_orphan, M))
        for b in range(B):
            query_of = np.argsort(hungarian(logits[b][:, cols]))            # column -> its query
            chain += z[b][query_of[n_lock:], n_lock:]                       # linked chain evidence over the whole pool
        new = np.sort(hungarian(chain))
        if np.array_equal(new, keep):
            break
        keep = new
    margin = np.sort(chain, 1)[:, -1] - np.sort(chain, 1)[:, -2]
    return dict(pool_idx=keep, rounds=rounds, activation_set=first, activation_kept=int(len(set(first) & set(keep))),
                chain_margin_z=float(np.median(margin) / B))


def arms_rect():
    ship, cnn = load("ship_rect"), load("cnn_rect")
    return dict(CNN_2748_Alone={n: cnn[n] for n in NAMES}, Shipped_2748=ship,
                Fused_FAB03={n: fuse(ship[n], cnn[n]) for n in NAMES})


def stage_discover():
    chars, _ = universe()
    pool = chars[N_LOCK:]
    M = len(pool)
    taus = [TAU[b // 4] for b in range(8)]
    rng = np.random.default_rng(SEED)
    hidden = np.sort(rng.choice(N_LOCK, 40, replace=False))                 # positive control: 40 known glyphs treated as unknown
    order = np.r_[np.setdiff1d(np.arange(N_LOCK), hidden), N_LOCK + np.arange(M), hidden]
    report = {}
    for arm, L in arms_rect().items():
        x = L["R20"]
        runs = dict(pooled=discover(x, taus=taus), mice1=discover(x[:4], taus=taus[:4]), mice2=discover(x[4:], taus=taus[4:]))
        sets = {k: [pool[i] for i in v["pool_idx"]] for k, v in runs.items()}
        # Negative control: mice2 reads the pool columns in a random order, so any agreement is chance.
        shuffled = x[4:].copy()
        shuffled[:, :, N_LOCK:] = shuffled[:, :, N_LOCK + rng.permutation(M)]
        ctrl = [pool[i] for i in discover(shuffled, taus=taus[4:])["pool_idx"]]
        # Positive control: can the same procedure recover known glyphs hidden among the pool?
        y = x[:, :, order]
        pos = {k: discover(y[sl], n_lock=260, n_orphan=80, taus=taus[sl])["pool_idx"]
               for k, sl in (("pooled", slice(0, 8)), ("mice1", slice(0, 4)), ("mice2", slice(4, 8)))}
        recall = {k: int((v >= M).sum()) for k, v in pos.items()}
        report[arm] = dict(
            discovered=sets, orphan40_agree=len(set(sets["mice1"]) & set(sets["mice2"])),
            pooled_in_mice1=len(set(sets["pooled"]) & set(sets["mice1"])), pooled_in_mice2=len(set(sets["pooled"]) & set(sets["mice2"])),
            negctrl_agree=len(set(sets["mice1"]) & set(ctrl)),
            rounds={k: v["rounds"] for k, v in runs.items()}, activation_kept={k: v["activation_kept"] for k, v in runs.items()},
            chain_margin_z={k: v["chain_margin_z"] for k, v in runs.items()},
            hidden_known_recall_of_40=recall,
            hidden_known_m1_m2_agree=int(len(set(pos["mice1"][pos["mice1"] >= M]) & set(pos["mice2"][pos["mice2"] >= M]))),
            pool_m1_m2_agree_with_hidden=int(len(set(pos["mice1"][pos["mice1"] < M]) & set(pos["mice2"][pos["mice2"] < M]))))
        log(f"{arm}: orphan40 m1∩m2 = {report[arm]['orphan40_agree']}/40 (control {report[arm]['negctrl_agree']}), "
            f"hidden-known recall {recall}, pooled = {''.join(sets['pooled'])}")
    (OUT / "discover.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))


# ───────────────────────── gates ─────────────────────────
def snippet(fn):
    lines, start = inspect.getsourcelines(fn)
    path = Path(inspect.getsourcefile(fn)).resolve().relative_to(Path.cwd().resolve())
    print(f"--- {path}:{start}-{start + len(lines) - 1}")
    for i, line in enumerate(lines):
        print(f"{path}:{start + i}: {line.rstrip()}")


def stage_gates():
    snippet(R.render)
    snippet(slack_sinkhorn)
    gen = json.loads((OUT / "generator.json").read_text())
    assert gen["gray_exact"] == gen["binary_exact"] == 2748 and gen["max_abs_diff_gray"] == gen["max_abs_diff_binary"] == 0
    parity = S.parity()
    assert parity["l79_vs_exp79_archive"] == 2720
    assert parity["w0_cached_live_logits_vs_exp85_archive"] >= 0.999 * 2720
    # Row-permutation invariance of Shipped + 1.5 * CNN on the shipped bank, 20 trials.
    _, pub, hires = S.cand_bank()
    kernel = S.kernel_for(pub)

    def shipped_r20():
        return S.arm_b_iso(S.l79(kernel, ("R20",), refine=True)["R20"], S.l84(hires, ("R20",))["R20"])
    perm = np.stack([np.random.default_rng(SEED + b).permutation(340) for b in range(8)])
    cnn = load("cnn_cand")["R20"]
    plain = fuse(shipped_r20(), cnn)
    S._mem["perm"] = perm
    moved = fuse(shipped_r20(), np.stack([cnn[b][perm[b]] for b in range(8)]))
    S._mem.pop("perm")
    ship_err = max(float(np.abs(moved[b] - plain[b][perm[b]]).max()) for b in range(8))
    cnn_err = json.loads((OUT / "cnn.json").read_text())["row_perm_err_cnn"]
    row_perm_err = max(ship_err, cnn_err)
    assert row_perm_err <= 1e-4, (ship_err, cnn_err)
    assert guard.verified()
    gates = dict(generator_2748_exact=True, w0_exp85_parity=parity["w0_cached_live_logits_vs_exp85_archive"] / 2720,
                 parity=parity, row_perm_err=row_perm_err, zero_gpl_verified=True)
    (OUT / "gates.json").write_text(json.dumps(gates, indent=1))
    log(json.dumps(gates))


if __name__ == "__main__":
    stage = sys.argv[1]
    globals()[f"stage_{stage}"]()
    assert guard.verified()
