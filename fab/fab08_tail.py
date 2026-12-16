"""FAB-08: what a query gets when its best column is one of the 40 unsupported tail columns.

The shipped bank has 300 identified unseen glyphs and 40 guessed tail glyphs. The tail columns still do a job in
the transport (they absorb queries that fit no identified glyph), but the image they output is a guess. Rule
under test: a query whose decision is a tail column outputs its best identified glyph instead, unless the tail
column is supported in several blocks.

    FAB_FOLD=4 python -B -m fab.fab08_tail fold        # emulation with truth, CNN evidence, exact OCF
    FAB_FOLD=4 python -B -m fab.fab08_tail fold_fused      # fused scorer, posterior argmax on emulated bank
    FAB_FOLD=4 python -B -m fab.fab08_tail fold_fused_eu   # same, forest-utility decode (FAB-07 path)
    python -B -m fab.fab08_tail public               # label-free statistics of the 8 public blocks
    python -B -m fab.fab08_tail build_alt            # optional drop_all / keep_3 NPZs (CPU, not default)
    python -B -m fab.fab08_tail build                # candidate file (local only, no submission)

`fold`: 40 of the fold's 340 glyphs are tagged "tail". `n_real` of them keep their true column, the others get a
decoy column (random table glyph with 14+ strokes), so the rule is read in worlds where 0, 4, 10 or all 40 tail
guesses are right. A column is supported in a block when it is the best column of its own best query.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

import fab.cleanroom as guard
from fab import fab03_render as R
from fab import fab03_shipped as S
from fab import fab03_t1_cleanroom as T

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"

SRC = Path("runs/fab03_t1_cleanroom")
OUT = Path("runs/fab08_t1_tail")
FOLD_OUT = Path("fab/runs/fab08_tail")
NAMES = ("R10a", "R10b", "R20")
TAU = (0.12, 0.12)
N_KNOWN, N_TAIL = 300, 40
N_REAL = (0, 4, 10, 40)
KEEP = (1, 2, 3)
DRAWS = 3
MOUSE = (("mice1", slice(0, 4)), ("mice2", slice(4, 8)))


def supported(P):
    """Per column: it is the best column of its own best query."""
    return P.argmax(1)[P.argmax(0)] == np.arange(P.shape[1])


def rules(pick, alt, support):
    """Decisions per rule. `pick`, `alt`: (blocks, rows) bank columns; `support`: blocks in which a column is supported."""
    tail = pick >= N_KNOWN
    out = dict(tail=pick, drop_all=np.where(tail, alt, pick))
    for k in KEEP:
        out[f"keep_{k}"] = np.where(tail & (support[pick] < k), alt, pick)
    return out


def stage_fold():
    import fab.fab02_t1_shipped_fusion as B
    from fab import fab06_openset as O
    from scripts.exp32_expected_ocf import posterior
    FOLD_OUT.mkdir(parents=True, exist_ok=True)
    table_gray, rank, wide, rest = O.open_set()
    is_14plus = np.flatnonzero(rest >= 3048)
    assert len(is_14plus) == 452
    report, memo = {}, {}
    for mi, m in enumerate(B.MICE):
        _, unseen, *_ = B.fold_data(m)
        pix = R.binarize(np.concatenate([table_gray[rank[unseen]], wide]))
        truth = pix[:340]
        ll = np.load(O.OUT / f"ll_f{B.FOLD}_{m}.npy").astype(np.float64)
        rng = np.random.default_rng(808 + B.FOLD)
        for n_real in N_REAL:
            rows, hist = {}, dict(known=np.zeros(5), real=np.zeros(5), fake=np.zeros(5))
            for _ in range(DRAWS):
                tagged = rng.permutation(340)[:N_TAIL]
                known = np.setdiff1d(np.arange(340), tagged)
                decoys = 340 + rng.choice(is_14plus, N_TAIL - n_real, replace=False)
                cols = np.r_[known, tagged[:n_real], decoys]                 # bank order: 300 identified, then the 40 tail columns
                P = [posterior(x[:, cols], B.SHIPPED_TAU[mi]) for x in ll]
                pick = np.stack([p.argmax(1) for p in P])
                alt = np.stack([p[:, :N_KNOWN].argmax(1) for p in P])
                support = np.sum([supported(p) for p in P], 0)
                for name, lo, hi in (("known", 0, N_KNOWN), ("real", N_KNOWN, N_KNOWN + n_real), ("fake", N_KNOWN + n_real, 340)):
                    hist[name] += np.bincount(support[lo:hi], minlength=5)
                for rule, choice in rules(pick, alt, support).items():
                    glyph = cols[choice]
                    new = sorted({(int(g), q) for block in glyph for q, g in enumerate(block)} - memo.keys())
                    if new:
                        memo.update(zip(new, T.pair_ocf(pix[[g for g, _ in new]], truth[[q for _, q in new]])))
                    rows.setdefault(rule, []).append(np.mean([[memo[int(g), q] for q, g in enumerate(block)] for block in glyph]))
            key = f"{m}/n_real={n_real}"
            report[key] = dict(ocf={r: float(np.mean(v)) for r, v in rows.items()},
                               supported_blocks_hist={k: (v / max(v.sum(), 1)).round(3).tolist() for k, v in hist.items()})
            base = report[key]["ocf"]["tail"]
            B.log(f"f{B.FOLD} {key}: tail {base:.3f} | " + " ".join(f"{r} {v - base:+.3f}" for r, v in report[key]["ocf"].items() if r != "tail")
                  + f" | share of columns supported in >=2 of 4 sessions: " + " ".join(f"{k} {sum(v[2:]):.3f}" for k, v in report[key]["supported_blocks_hist"].items()))
    (FOLD_OUT / f"fold_f{B.FOLD}.json").write_text(json.dumps(dict(
        fold=B.FOLD, draws=DRAWS, evidence="CNN only, 4 trials of one session, highest posterior column", report=report), indent=1))


def _fold_fused_worlds(decode):
    import fab.fab02_t1_shipped_fusion as B
    from scripts.exp32_expected_ocf import posterior
    assert B.FOLD in B.OUTER_FOLDS
    star = B.frozen_alpha()
    FOLD_OUT.mkdir(parents=True, exist_ok=True)
    _, fd, _ = B.shipped(B.FOLD)
    util = fd["U"].astype(np.float64)
    cnn = [np.load(B.OUT / f"cnn_render_f{B.FOLD}_{m}.npy") for m in B.MICE]
    train_rank = np.array(json.loads((SRC / "generator.json").read_text())["train_rank"])
    report, memo = {}, {}

    def choose(P, cols, mi):
        q = np.arange(340)
        if decode == "eu":
            pick, alt = [], []
            for p in P:
                eu = p * util[q[:, None], cols[None, :]]
                pick.append(eu.argmax(1))
                k = cols[:N_KNOWN]
                alt.append((p[:, :N_KNOWN] * util[q[:, None], k[None, :]]).argmax(1))
            return np.stack(pick), np.stack(alt)
        return np.stack([p.argmax(1) for p in P]), np.stack([p[:, :N_KNOWN].argmax(1) for p in P])

    for mi, m in enumerate(B.MICE):
        _, unseen, *_ = B.fold_data(m)
        truth = R.binarize(np.load(SRC / "level1_gray.npy")[train_rank[unseen]])
        pix = truth
        logits = [B.fuse(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[mi][s], star) for s in range(4)]
        rng = np.random.default_rng(908 + B.FOLD)
        for n_real in N_REAL:
            rows, hist = {}, dict(known=np.zeros(5), real=np.zeros(5), fake=np.zeros(5))
            for _ in range(DRAWS):
                tagged = rng.permutation(340)[:N_TAIL]
                known = np.setdiff1d(np.arange(340), tagged)
                decoys = rng.choice(known, N_TAIL - n_real, replace=False) if n_real < N_TAIL else np.array([], int)
                cols = np.r_[known, tagged[:n_real], decoys]
                P = [posterior(x[:, cols], TAU[mi]) for x in logits]
                pick, alt = choose(P, cols, mi)
                support = np.sum([supported(p) for p in P], 0)
                for name, lo, hi in (("known", 0, N_KNOWN), ("real", N_KNOWN, N_KNOWN + n_real), ("fake", N_KNOWN + n_real, 340)):
                    hist[name] += np.bincount(support[lo:hi], minlength=5)
                for rule, choice in rules(pick, alt, support).items():
                    glyph = cols[choice]
                    new = sorted({(int(g), q) for block in glyph for q, g in enumerate(block)} - memo.keys())
                    if new:
                        memo.update(zip(new, T.pair_ocf(pix[[g for g, _ in new]], truth[[q for _, q in new]])))
                    rows.setdefault(rule, []).append(np.mean([[memo[int(g), q] for q, g in enumerate(block)] for block in glyph]))
            key = f"{m}/n_real={n_real}"
            report[key] = dict(ocf={r: float(np.mean(v)) for r, v in rows.items()},
                               supported_blocks_hist={k: (v / max(v.sum(), 1)).round(3).tolist() for k, v in hist.items()},
                               tail_pick_frac=float(np.mean(pick >= N_KNOWN)) if n_real == 0 else None)
            base = report[key]["ocf"]["tail"]
            B.log(f"f{B.FOLD} fused-{decode} {key}: tail {base:.3f} | " + " ".join(f"{r} {v - base:+.3f}" for r, v in report[key]["ocf"].items() if r != "tail"))
    tag = f"fold_fused_f{B.FOLD}" if decode == "post" else f"fold_fused_{decode}_f{B.FOLD}"
    (FOLD_OUT / f"{tag}.json").write_text(json.dumps(dict(
        fold=B.FOLD, draws=DRAWS, alpha=star, tau=TAU, decode=decode, report=report), indent=1))


def stage_fold_fused():
    _fold_fused_worlds("post")


def stage_fold_fused_eu():
    _fold_fused_worlds("eu")


def public():
    """Fused posteriors, expected-utility decisions and support counts of the 8 public blocks."""
    from scripts.exp32_expected_ocf import posterior
    with np.load(SRC / "cand_shipped.npz") as z:
        util, ids, live = z["util"], z["ids"], z["live"]
    with np.load(SRC / "square_CleanTail340.npz") as z:
        chars, pix = [str(c) for c in z["chars"]], z["pix"]
        cnn = {n: z[f"cnn_{n}"].astype(np.float64) for n in NAMES}
    assert chars == list(S.cand_bank()[0]) and pix.shape == (340, 64, 64)
    with np.load(".cache_tmp/exp99_t1_cal/public_exp85_logits.npz") as z:
        ship = dict(zip(NAMES, z["logits"].astype(np.float64)))
    assert (S.decode(ship["R20"], util, (0.16, 0.12)) == live).all()
    out = {}
    for n in NAMES:
        P = np.stack([posterior(T.fuse(ship[n][b], cnn[n][b]), TAU[b // 4]) for b in range(8)])
        eu = P @ util.T
        out[n] = dict(P=P, pick=eu.argmax(2), alt=eu[:, :, :N_KNOWN].argmax(2), hit=np.stack([supported(p) for p in P]))
    return out, util, ids, live, chars, pix


def stage_public():
    OUT.mkdir(parents=True, exist_ok=True)
    ev, util, ids, live, chars, pix = public()
    stats = {}
    for m, sl in MOUSE:
        support = {n: ev[n]["hit"][sl].sum(0) for n in NAMES}
        a, b = ev["R10a"]["pick"][sl], ev["R10b"]["pick"][sl]
        row = dict(
            supported_blocks_hist_R20={k: np.bincount(support["R20"][lo:hi], minlength=5).tolist() for k, lo, hi in (("identified_300", 0, 300), ("tail_40", 300, 340))},
            tail_supported_in_2plus_blocks="".join(chars[c] for c in np.flatnonzero(support["R20"] >= 2) if c >= N_KNOWN),
            half_a_decision_repeated_in_half_b_pct=dict(identified=float((a == b)[a < N_KNOWN].mean() * 100), tail=float((a == b)[a >= N_KNOWN].mean() * 100)),
            rows_on_tail_R20=int((ev["R20"]["pick"][sl] >= N_KNOWN).sum()), rules={})
        for rule in ("tail", "drop_all") + tuple(f"keep_{k}" for k in KEEP):
            half = {n: rules(ev[n]["pick"][sl], ev[n]["alt"][sl], support[n])[rule] for n in NAMES}
            ocf = T.pair_ocf(pix[half["R10a"]].reshape(-1, 64, 64), pix[half["R10b"]].reshape(-1, 64, 64))
            row["rules"][rule] = dict(changed_vs_tail_pct=float((half["R20"] != ev["R20"]["pick"][sl]).mean() * 100),
                                      id_10v10_pct=float((half["R10a"] == half["R10b"]).mean() * 100),
                                      split_half_pairwise_ocf=float(ocf.mean()), rows_on_tail=int((half["R20"] >= N_KNOWN).sum()))
        stats[m] = row
        print(m, json.dumps(row, ensure_ascii=False), flush=True)
    (OUT / "public_stats.json").write_text(json.dumps(dict(tau=TAU, stats=stats, submitted=False), ensure_ascii=False, indent=1))
    assert guard.verified()


def stage_build_alt():
    """Optional assembly NPZs: drop_all and keep_3 on the FAB-07 fused scorer (not the default candidate)."""
    chain = Path("runs/fab04_t1_chain")
    ev, _, ids, _, _, pix = public()
    support = ev["R20"]["hit"].sum(0)
    base = ev["R20"]["pick"]
    alt = ev["R20"]["alt"]
    chain.mkdir(parents=True, exist_ok=True)
    meta = []
    for rule in ("drop_all", "keep_3"):
        pick = rules(base, alt, support)[rule]
        pixels = pix[pick].reshape(2720, 64, 64)
        path = chain / f"task1_fused_{rule}_2720.npz"
        np.savez_compressed(path, sample_id=ids.ravel(), pixels=pixels, choice=pick.ravel(), tau=np.array(TAU),
                            rule=rule, base="fab07_fused", submitted=False)
        meta.append(dict(rule=rule, path=str(path), rows_on_tail=int((pick >= N_KNOWN).sum())))
        print(rule, meta[-1], flush=True)
    (chain / "REPORT_fab08_alt.json").write_text(json.dumps(dict(alternates=meta, submitted=False), indent=1))
    assert guard.verified()


if __name__ == "__main__":
    globals()[f"stage_{sys.argv[1]}"]()
