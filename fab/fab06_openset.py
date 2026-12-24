"""FAB-06 fold check: what should a query get when its glyph is not in the bank?

The shipped bank gives 40 of the 340 Task 1 columns to 14-stroke guesses that the evidence does not support
(FAB-03). A query of an unidentified glyph is then forced onto one of 40 wrong columns. Alternative: such a
query takes its best look-alike from a large open set of glyphs.

Emulation with truth, validation fold, CNN evidence (4 trials per session): 40 of the 340 unseen glyphs lose
their columns ("orphans"). Arms:
- decoy_tail   bank = 300 true columns + 40 decoy columns (random 14+ stroke table glyphs), as shipped
- open_rows    as decoy_tail, but a query that lands on a decoy column takes its best column of the open set
- open_slack   slack-row transport over 300 true columns + the open set, per-query best column
- oracle_bank  bank = all 340 true columns (upper bound)
The open set (10,088 glyphs: 9,336 outside the table + the 752 table glyphs outside the 2,748) holds no fold
glyph, so an orphan can only be matched by a look-alike. Exact official OCF of the chosen render against the
true image.

    FAB_FOLD=4 python -B -m fab.fab06_openset evidence
    FAB_FOLD=4 python -B -m fab.fab06_openset score
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B
from fab import fab03_render as R
from fab import fab03_t1_cleanroom as T

SRC = Path("runs/fab03_t1_cleanroom")
OUT = B.OUT.parent / "fab06_openset"
DRAWS = 3
N_ORPHAN = 40


def open_set():
    """Renders of the fold's 340 unseen glyphs, then the open set (table glyphs outside the 2,748, then 9,336)."""
    gen = json.loads((SRC / "generator.json").read_text())
    table_gray = np.load(SRC / "level1_gray.npy")
    rank = np.array(gen["train_rank"])
    rest = np.setdiff1d(np.arange(3500), rank)
    with np.load(SRC / "universe.npz") as z:
        wide = z["gray"]
    assert len(rest) == 752 and len(wide) == 9336
    return table_gray, rank, np.concatenate([table_gray[rest], wide]), rest


def stage_evidence():
    import torch
    import scripts.exp228_whitened_v1_cnn as E
    sys.path.insert(0, "sources/participant_package_en")
    from src.dataloader import load_images
    OUT.mkdir(parents=True, exist_ok=True)
    table_gray, rank, wide, _ = open_set()
    pics = load_images(Path("data/official_dataset"))
    for m in B.MICE:
        D = E.UNITS[m] * E.BINS
        seen, unseen, train, cal, z_full, z_proxy, z_unseen = B.fold_data(m)
        assert np.array_equal(table_gray[rank[unseen]], pics[unseen])                # clean-room render = true image
        gray = np.concatenate([table_gray[rank[unseen]], wide])
        img_seen, img = B.images_of(seen), E.tensor(R.binarize(gray)[:, None].astype(np.float32) / 255.0)

        def load(tag, epochs):
            state = torch.load(B.CKPT / f"{m}-{tag}.pt", map_location="cpu", weights_only=True)
            assert len(state["losses"]) == epochs
            net = B.encoder(m)
            net.load_state_dict(state["model"])
            return net
        P = np.stack([E.predict(load(f"proxy{s}", E.PROXY_EPOCHS), img_seen[torch.as_tensor(cal, device=E.DEVICE)],
                                tta=True, shared=False) for s in E.PROXY_SEEDS])
        nets = [load(f"full{s}", E.FULL_EPOCHS) for s in E.FULL_SEEDS]
        mu_full = np.mean([E.predict(n, img_seen, tta=True, shared=False) for n in nets], 0)
        mu = np.mean([E.predict(n, img, tta=True, shared=False) for n in nets], 0)
        del nets
        torch.mps.empty_cache()
        pred = np.concatenate([p.reshape(-1, D) for p in P for _ in range(4)])
        true = np.concatenate([z_proxy[:, cal, r].reshape(-1, D) for _ in P for r in range(4)])
        pack = E.fit_eigenpack(E.residual_cov(z_full), mu_full.reshape(-1, D), pred, true, n=1)
        pack["n"] = 4
        pack["V"] = np.einsum("dk,de,ek->k", pack["basis"], E.residual_cov(z_unseen), pack["basis"]).clip(0.02)
        ll = np.stack([E.ll_calibrated_eigen(z_unseen[s].mean(1), mu[s], pack) for s in range(4)])
        assert ll.shape == (4, 340, len(gray)) and np.isfinite(ll).all()
        np.save(OUT / f"ll_f{B.FOLD}_{m}.npy", ll.astype(np.float32))
        B.log(f"f{B.FOLD} {m}: evidence {ll.shape}, top-1 on the 340 true columns "
              f"{[round(float((x[:, :340].argmax(1) == np.arange(340)).mean()), 3) for x in ll]}")


def decisions(ll, orphans, decoys, tau):
    """Chosen column (index into the 340 + open-set axis) of every query, per arm. `ll`: (340, 340 + W)."""
    from scripts.exp32_expected_ocf import posterior
    known = np.setdiff1d(np.arange(340), orphans)
    wide = np.arange(340, ll.shape[1])
    out = {"oracle_bank": posterior(ll[:, :340], tau).argmax(1)}
    cols = np.r_[known, decoys]
    closed = cols[posterior(ll[:, cols], tau).argmax(1)]
    out["decoy_tail"] = closed
    z = T.rowz(ll)
    z = z - z.mean(0)
    look = wide[z[:, wide].argmax(1)]
    out["open_rows"] = np.where(np.isin(closed, decoys), look, closed)
    cols = np.r_[known, wide]
    out["open_slack"] = cols[T.slack_sinkhorn(ll[:, cols], len(known), N_ORPHAN, tau).argmax(1)]
    return out


def stage_score():
    table_gray, rank, wide, rest = open_set()
    is_14plus = np.flatnonzero(rest >= 3048)                                    # table glyphs with 14+ strokes, as open-set index
    assert len(is_14plus) == 452
    memo, report = {}, {}
    for mi, m in enumerate(B.MICE):
        _, unseen, *_ = B.fold_data(m)
        pix = R.binarize(np.concatenate([table_gray[rank[unseen]], wide]))
        truth = pix[:340]
        ll = np.load(OUT / f"ll_f{B.FOLD}_{m}.npy").astype(np.float64)
        rng = np.random.default_rng(606 + B.FOLD)
        for regime, blocks in (("R4", list(ll)), ("R16", [ll.mean(0)])):
            rows = {}
            for d in range(DRAWS):
                orphans = np.sort(rng.choice(340, N_ORPHAN, replace=False))
                decoys = 340 + np.sort(rng.choice(is_14plus, N_ORPHAN, replace=False))
                for x in blocks:
                    for arm, pick in decisions(x, orphans, decoys, B.SHIPPED_TAU[mi]).items():
                        new = sorted({(int(p), q) for q, p in enumerate(pick)} - memo.keys())
                        if new:
                            scores = T.pair_ocf(pix[[p for p, _ in new]], truth[[q for _, q in new]])
                            memo.update(zip(new, scores))
                        s = np.array([memo[int(p), q] for q, p in enumerate(pick)])
                        mask = np.isin(np.arange(340), orphans)
                        rows.setdefault(arm, []).append((s.mean(), s[mask].mean(), s[~mask].mean(), float(np.mean(pick[~mask] == np.flatnonzero(~mask)))))
            report[f"{m}/{regime}"] = {arm: dict(zip(("all", "orphan_rows", "known_rows", "known_top1"), np.mean(v, 0).tolist())) for arm, v in rows.items()}
            for arm, v in report[f"{m}/{regime}"].items():
                B.log(f"f{B.FOLD} {m} {regime} {arm:<12} all {v['all']:.3f} | 40 orphan rows {v['orphan_rows']:.3f} | 300 known rows {v['known_rows']:.3f} (top-1 {v['known_top1']:.3f})")
    (OUT / f"score_f{B.FOLD}.json").write_text(json.dumps(dict(fold=B.FOLD, draws=DRAWS, evidence="CNN only, binary clean-room renders", report=report), indent=1))


if __name__ == "__main__":
    globals()[f"stage_{sys.argv[1]}"]()
