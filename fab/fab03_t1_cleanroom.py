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
        np.savez(OUT / f"templates_{m}.npz", **banks)
        np.savez(OUT / f"pack_{m}.npz", **{k: v for k, v in ens.pack.items()})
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
def slack_sinkhorn(logits, n_lock, n_orphan, tau, tol=1e-5, max_iter=50_000):
    """Known-locked slack-row transport plan for one block.

    Rows: the queries (mass 1 each) plus one slack row of mass M - n_orphan that may only feed
    the M pool columns (zero kernel on the locked columns, one on the pool). Columns: mass 1.
    A pool column therefore keeps query mass only if queries out-bid the slack row for it; the
    locked columns must be explained by queries. Returns the query rows of the plan."""
    Q, N = logits.shape
    M = N - n_lock
    assert Q == n_lock + n_orphan and M >= n_orphan
    x = logits - logits.mean(1, keepdims=True)
    x = x - x.mean(0)
    x = x / max(float(np.median(x.std(1))) * tau, 1e-5)
    kernel = np.exp(np.clip(x - x.max(1, keepdims=True), -60, 0))            # same clipping as the shipped posterior
    mass = np.ones(Q)
    if M > n_orphan:
        kernel = np.vstack([kernel, np.r_[np.zeros(n_lock), np.ones(M)]])
        mass = np.r_[mass, M - n_orphan]
    v = np.ones(N)
    for it in range(max_iter):
        u = mass / (kernel @ v)
        v = 1.0 / (kernel.T @ u)
        if it % 50 == 49 and np.abs(u * (kernel @ v) - mass).max() < tol:
            break
    plan = kernel * u[:, None] * v
    assert np.abs(plan.sum(0) - 1).max() < 1e-6 and np.abs(plan.sum(1) - mass).max() < 1e-3, np.abs(plan.sum(1) - mass).max()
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


# ───────────────────────── square banks and label-free verification ─────────────────────────
def banks340():
    """Three 340-banks: the shipped bitmaps, the same identities rendered clean-room, and the
    300 identified glyphs plus the 40 discovered by the fused scorer."""
    chars, gray, tail, tail_gray = locked300()
    uni_chars, uni_gray = universe()
    found = json.loads((OUT / "discover.json").read_text())["Fused_FAB03"]["discovered"]["pooled"]
    cols = np.r_[np.arange(N_LOCK), [uni_chars.index(c) for c in found]]
    _, pub, hires = S.cand_bank()
    cnn_rect, cnn_tail, cnn_cand = load("cnn_rect"), load("cnn_tail"), load("cnn_cand")
    return dict(
        CAND_BITS=dict(chars=chars + tail, l79_pix=pub, pix=hires, cnn=cnn_cand),
        CleanTail340=dict(chars=chars + tail, pix=R.binarize(np.concatenate([gray, tail_gray])),
                          cnn={n: np.concatenate([cnn_rect[n][:, :, :N_LOCK], cnn_tail[n]], 2) for n in NAMES}),
        CleanRoom340=dict(chars=[uni_chars[i] for i in cols], pix=R.binarize(uni_gray[cols]),
                          cnn={n: cnn_rect[n][:, :, cols] for n in NAMES}))


def stage_square():
    for name, bank in banks340().items():
        kernel = S.kernel_for(bank.get("l79_pix", bank["pix"]))
        base, twin = S.l79(kernel, NAMES, refine=True), S.l84(bank["pix"], NAMES)
        ship = {n: S.arm_b_iso(base[n], twin[n]) for n in NAMES}
        np.savez(OUT / f"square_{name}.npz", chars=np.array(bank["chars"]), pix=bank["pix"],
                 util=S.forest_utility(bank.get("l79_pix", bank["pix"])),
                 **{f"ship_{n}": ship[n] for n in NAMES}, **{f"cnn_{n}": bank["cnn"][n] for n in NAMES})
        log(f"square bank {name} scored")


def diagnose(L, shuffle=False):
    """Label-free agreement of one scorer on one 340-bank. Chains are linked with trials 1-10
    (one query per candidate and block, Hungarian) and judged with trials 11-20."""
    rng = np.random.default_rng(SEED + 7)
    A = np.stack([hungarian(x) for x in L["R10a"]])
    zb = rowz(L["R10b"])
    if shuffle:                                                     # second half read in a random query order
        zb = np.stack([x[rng.permutation(340)] for x in zb])
    Bh = np.stack([hungarian(x) for x in zb])
    out, top = {}, []
    for mi, m in enumerate(("m1", "m2")):
        sl = slice(4 * mi, 4 * mi + 4)
        same = A[sl] == Bh[sl]
        out[f"{m}_10v10_ID%"] = float(same.mean() * 100)
        out[f"{m}_10v10_ID%_orphan_columns"] = float(np.mean([s[np.argsort(a)[N_LOCK:]].mean() for s, a in zip(same, A[sl])]) * 100)
        chain = sum(z[np.argsort(a)] for z, a in zip(zb[sl], A[sl]))            # (candidate chain, candidate)
        top.append(chain.argmax(1))
        out[f"{m}_4day_agree%"] = float((top[-1] == np.arange(340)).mean() * 100)
        out[f"{m}_4day_agree%_orphan_columns"] = float((top[-1] == np.arange(340))[N_LOCK:].mean() * 100)
    out["m1_m2_340_agree%"] = float((top[0] == top[1]).mean() * 100)
    out["m1_m2_orphan40_chain_agree"] = int((top[0] == top[1])[N_LOCK:].sum())
    return out


def pair_ocf(pred, truth):
    """Official PNG-parity OCF of image pairs (identical pairs are 100 by definition)."""
    from multiprocessing import get_context
    from fab.ocf_pool import _chunk
    out = np.full(len(pred), 100.0)
    diff = np.flatnonzero((pred != truth).any((1, 2)))
    if len(diff):
        jobs = [(pred[i], truth[i]) for i in np.array_split(diff, max(1, len(diff) // 16))]
        with get_context("spawn").Pool(6) as pool:
            out[diff] = np.concatenate(pool.map(_chunk, jobs, chunksize=1))
    assert np.isfinite(out).all()
    return out


def stage_verify():
    disc = json.loads((OUT / "discover.json").read_text())
    gates = json.loads((OUT / "gates.json").read_text())
    sq = {}
    for name in ("CAND_BITS", "CleanTail340", "CleanRoom340"):
        with np.load(OUT / f"square_{name}.npz") as z:
            sq[name] = dict(chars=[str(c) for c in z["chars"]], pix=z["pix"], util=z["util"],
                            ship={n: z[f"ship_{n}"].astype(np.float64) for n in NAMES},
                            cnn={n: z[f"cnn_{n}"].astype(np.float64) for n in NAMES})
        sq[name]["fused"] = {n: fuse(sq[name]["ship"][n], sq[name]["cnn"][n]) for n in NAMES}
    exact = np.load(".cache_tmp/exp99_t1_cal/public_exp85_logits.npz")["logits"].astype(np.float64)   # shipped, n=2,748 twin
    rows = [("CNN_2748_Alone", "CleanRoom340", diagnose(sq["CleanRoom340"]["cnn"]), disc["CNN_2748_Alone"]["orphan40_agree"]),
            ("Shipped_2748", "CleanRoom340", diagnose(sq["CleanRoom340"]["ship"]), disc["Shipped_2748"]["orphan40_agree"]),
            ("Fused_FAB03_CAND_BITS", "CAND_BITS", diagnose(sq["CAND_BITS"]["fused"]), None),
            ("Fused_FAB03_CleanRoom340", "CleanRoom340", diagnose(sq["CleanRoom340"]["fused"]), disc["Fused_FAB03"]["orphan40_agree"]),
            ("NegCtrl_Shuffled", "CleanRoom340", diagnose(sq["CleanRoom340"]["fused"], shuffle=True), disc["Fused_FAB03"]["negctrl_agree"])]
    extra = [("Fused_FAB03_CleanTail340", "CleanTail340", diagnose(sq["CleanTail340"]["fused"]), None),
             ("Shipped_exact_refit_twin", "CAND_BITS", diagnose(dict(R10a=exact[0], R10b=exact[1], R20=exact[2])), None),
             ("Fused_exact_refit_twin", "CAND_BITS",
              diagnose({n: fuse(exact[i], sq["CAND_BITS"]["cnn"][n]) for i, n in ((0, "R10a"), (1, "R10b"), (2, "R20"))}), None)]

    # Split-half pairwise OCF of the decoded images, old bank against new bank.
    ocf = {}
    for name in ("CAND_BITS", "CleanTail340", "CleanRoom340"):
        b = sq[name]
        a_img, b_img = (b["pix"][S.decode(b["fused"][n], b["util"], TAU)].reshape(-1, 64, 64) for n in ("R10a", "R10b"))
        v = pair_ocf(a_img, b_img).reshape(8, 340)
        ocf[name] = dict(m1=float(v[:4].mean()), m2=float(v[4:].mean()))

    fused_new, fused_old = rows[3][2], rows[2][2]
    agree = disc["Fused_FAB03"]["orphan40_agree"]
    beats = all(fused_new[f"{m}_10v10_ID%"] > fused_old[f"{m}_10v10_ID%"] for m in ("m1", "m2"))
    control_ok = max(v for k, v in rows[4][2].items() if k.endswith("%")) <= 1.0
    assert control_ok, rows[4][2]
    locked = agree >= 20 and beats
    verdict = "T1_CLEANROOM_LOCKED" if locked else "T1_CLEANROOM_NOT_LOCKED"

    # Task 1 predictions: fused scorer, shipped decode, crisp clean-room renders.
    final = "CleanRoom340" if locked else "CleanTail340"
    b, ids = sq[final], S.sample_ids()
    from scripts.exp32_expected_ocf import posterior
    post = np.stack([posterior(x, TAU[i // 4]) for i, x in enumerate(b["fused"]["R20"])])
    choice = np.stack([(p @ b["util"].T).argmax(1) for p in post])
    pixels = b["pix"][choice].reshape(2720, 64, 64)
    assert pixels.dtype == np.uint8 and set(np.unique(pixels)) == {0, 255} and len(set(ids.ravel())) == 2720
    np.savez_compressed(OUT / "task1_cleanroom_2720.npz", sample_id=ids.ravel(), pixels=pixels, choice=choice.ravel(),
                        posterior=post.reshape(2720, 340).astype(np.float16), bank_chars=np.array(b["chars"]), bank_pixels=b["pix"],
                        bank=final, verdict=verdict, scorer="Shipped(L79 + EXP84-v4 twin, Arm_B_iso) + 1.5 * CNN_2748",
                        tau=np.array(TAU), submitted=False)

    r16 = {f: json.loads(Path(f"fab/runs/fab02_t1_shipped/r16_f{f}.json").read_text())["reads"] for f in (4, 5)}
    wall = (time.time() - float((OUT / "start").read_text())) / 60
    report = dict(
        experiment="FAB-03_REFIT2748_CLEANROOM_T1", ALLOW_KAGGLE_SUBMIT=False, NO_SUBMIT=True, submitted=False,
        f4_R16=r16[4], f5_R16=r16[5], gates=gates, pool=json.loads((OUT / "pool.json").read_text()),
        cnn=json.loads((OUT / "cnn.json").read_text()), discovery=disc,
        table=[dict(arm=a, bank=k, **d, m1_m2_orphan40_agree=o) for a, k, d, o in rows],
        extra_rows=[dict(arm=a, bank=k, **d) for a, k, d, _ in extra],
        split_half_pairwise_ocf=ocf, discovered_40="".join(disc["Fused_FAB03"]["discovered"]["pooled"]),
        verdict=verdict, verdict_rule="orphan40_agree >= 20 and fused 10v10 ID% higher than CAND_BITS on both mice",
        saved_bank=final, wall_minutes=wall,
        definitions={"10v10_ID%": "queries given the same candidate by one-to-one assignment on trials 1-10 and on trials 11-20",
                     "4day_agree%": "chains linked on trials 1-10 whose summed 4-day evidence on trials 11-20 has the linking candidate on top",
                     "m1_m2_340_agree%": "candidates whose mice1 chain and mice2 chain have the same top candidate on trials 11-20",
                     "m1_m2_orphan40_agree": "characters found by both mice when each discovers its own 40 from the pool",
                     "NegCtrl_Shuffled": "trials 11-20 read in a random query order; discovery control gives mice2 a shuffled pool"},
        disclosures=["twin term uses the EXP84-v4 fold bag; the n=2,748 twin refit is no longer on disk",
                     "discovery over 300+M uses EXP79 without the square-only cross-session refinement",
                     "optional readout-slot refinement not run"])
    (OUT / "REPORT_fab03.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))

    def r(f, key):
        x = r16[f][key]
        return f"{x['shipped']:.3f}->{x['fused']:.3f} ({x['delta']:+.3f}, z {x['z']:.2f})"
    print("(1) f4_R16 tau.22 " + r(4, "tau0.22_cnn_input_render") + " | tau.08 " + r(4, "tau0.08_cnn_input_render"))
    print("    f5_R16 tau.22 " + r(5, "tau0.22_cnn_input_render") + " | tau.08 " + r(5, "tau0.08_cnn_input_render"))
    print(f"    generator_2748_exact={gates['generator_2748_exact']} w0_exp85_parity={gates['w0_exp85_parity']:.4f} "
          f"row_perm_err={gates['row_perm_err']:.1e} zero_gpl_verified={gates['zero_gpl_verified']}")
    print("(2) arm | bank | m1_10v10_ID% | m2_10v10_ID% | m1_4day_agree% | m2_4day_agree% | m1_m2_340_agree% | m1_m2_orphan40_agree (/40)")
    for a, k, d, o in rows + extra:
        print(f"    {a} | {k} | {d['m1_10v10_ID%']:.1f} | {d['m2_10v10_ID%']:.1f} | {d['m1_4day_agree%']:.1f} | {d['m2_4day_agree%']:.1f} | "
              f"{d['m1_m2_340_agree%']:.1f} | {'-' if o is None else o}")
    print(f"    split-half pairwise OCF (m1, m2): " + ", ".join(f"{k} {v['m1']:.2f}/{v['m2']:.2f}" for k, v in ocf.items()))
    print(f"(3) discovered 40: {report['discovered_40']}")
    print(f"    verdict: {verdict} (orphan40 {agree}/40, beats CAND_BITS on both mice: {beats}); saved bank {final}")
    print(f"wall-time {wall:.1f} min | ALLOW_KAGGLE_SUBMIT=False NO_SUBMIT=True | no submission made")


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
    # The EXP79 engine works in float32 on log-likelihoods of magnitude 1e5 (one ulp is 0.008), so the
    # tolerance is applied in units of a query row's spread: the unit `fuse` and the decoder work in.
    raw_err = max(float(np.abs(moved[b] - plain[b][perm[b]]).max()) for b in range(8))
    ship_err = max(float(np.abs(moved[b] - plain[b][perm[b]]).max() / plain[b].std(1).min()) for b in range(8))
    same_choice = all((moved[b].argmax(1) == plain[b][perm[b]].argmax(1)).all() for b in range(8))
    cnn_err = json.loads((OUT / "cnn.json").read_text())["row_perm_err_cnn"]
    row_perm_err = max(ship_err, cnn_err)
    assert row_perm_err <= 1e-4 and same_choice, (ship_err, cnn_err, same_choice)
    assert guard.verified()
    gates = dict(generator_2748_exact=True, w0_exp85_parity=parity["w0_cached_live_logits_vs_exp85_archive"] / 2720,
                 parity=parity, row_perm_err=row_perm_err, row_perm_err_units="query-row standard deviations",
                 row_perm_abs_err_float32_logits=raw_err, row_perm_abs_err_cnn_float64=cnn_err, row_perm_same_choices=same_choice,
                 zero_gpl_verified=True)
    (OUT / "gates.json").write_text(json.dumps(gates, indent=1))
    log(json.dumps(gates))


if __name__ == "__main__":
    stage = sys.argv[1]
    globals()[f"stage_{stage}"]()
    assert guard.verified()
