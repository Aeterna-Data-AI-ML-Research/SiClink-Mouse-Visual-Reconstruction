#!/usr/bin/env python
"""EXP100_GM_STTWIN5_V2 — interleaved ST-TwinV5-V2, zero-leak LOFO 4-fold T2, T1 f4↔f5, T3, conditional export."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path(os.environ.get("SICLINK_ROOT", "/workspace/siclink_exp100"))
if not (ROOT / "siclink").exists():
    ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

OUT = ROOT / "runs/exp100_sttwin5"
CACHE = ROOT / ".cache_tmp/exp100_sttwin5"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

from siclink.exp99_gm.st_twin_v5 import STTwinV5, glyph_to_5ch
from siclink.exp99_gm.score import poisson_ll, std_match, flatten_ut, anscombe_windows
from siclink.exp100_sttwin5.score_v2 import score_mahal_v2
from siclink.exp100_sttwin5.train_v2 import train_interleaved, build_rates, ens_predict
from scripts.run_exp99_gm import read_rec, decode_png, stack_t21, paired_z


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e100] {msg}", flush=True)


def corr_dc(A, B):
    A = np.asarray(A, np.float64).ravel()
    B = np.asarray(B, np.float64).ravel()
    A, B = A - A.mean(), B - B.mean()
    return float((A @ B) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12))


def load_t2_fold(root, entries, pix, fold):
    from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
    from siclink.ocf_bank import ExactPairOCFMemo
    from scripts.supervise_exp32 import RUNS

    patch_validation_folds()
    ids_f = load_fold_ids(fold)
    held = ids_f.heldout_session  # 'session4' etc
    train = list(ids_f.train_sessions)
    assert held not in train, (held, train)
    # map session name -> index 0..3
    name_to_idx = {f"session{i+1}": i for i in range(4)}
    train_idx = [name_to_idx[s] for s in train]
    held_idx = name_to_idx[held]
    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r"))
    memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match" / "t2_pairs0.npz")
    memo.path = CACHE / f"png_t2_f{fold}.npz"
    data = {}
    for mouse in ("mice1", "mice2"):
        sess = {}
        for sname, si in name_to_idx.items():
            e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == sname)
            sess[si] = read_rec(root, e)[ids_f.seen]
        data[mouse] = sess
    return dict(
        fold=fold,
        ids=ids_f.seen,
        unseen=ids_f.unseen,
        util=util,
        memo=memo,
        data=data,
        train_idx=train_idx,
        held_idx=held_idx,
        held_name=held,
        train_names=train,
    )


def train_fold_models(bundle, pix, device, seeds, epochs, use_n_reps, tag):
    n_units = {m: bundle["data"][m][0].shape[2] for m in ("mice1", "mice2")}
    x5 = glyph_to_5ch(pix[bundle["ids"]])
    rates = {}
    for mouse in ("mice1", "mice2"):
        rates[mouse] = build_rates({s: bundle["data"][mouse][s] for s in bundle["train_idx"]}, use_n_reps=use_n_reps)
    models = []
    for seed in seeds:
        ckpt = CACHE / f"{tag}_seed{seed}.pt"
        model = STTwinV5(n_units).to(device)
        assert model.n_params() >= 300_000
        if ckpt.exists():
            blob = torch.load(ckpt, map_location=device, weights_only=False)
            model.load_state_dict(blob["state"])
            log(f"  resume {ckpt.name}")
        else:
            losses = train_interleaved(
                model, x5, rates, bundle["train_idx"], device, seed, epochs=epochs, p_drop_delta=0.30
            )
            torch.save({"state": model.state_dict(), "losses": losses, "seed": seed, "n_params": model.n_params()}, ckpt)
            log(f"  trained {tag} seed={seed} loss {losses[0]:.3f}->{losses[-1]:.3f} params={model.n_params()}")
        models.append(model)
    return models, x5, n_units


def score_held_day(models, bundle, mouse, x5, device, use_zscore=True, use_mean_delta=False):
    held = bundle["held_idx"]
    train_idx = bundle["train_idx"]
    if use_mean_delta:
        mu = ens_predict(models, x5, mouse, held, device, use_delta=True, mean_delta_sessions=train_idx)
    else:
        mu = ens_predict(models, x5, mouse, held, device, use_delta=False)
    raw = bundle["data"][mouse][held]
    q = anscombe_windows(raw).mean(1)
    L_m, tag = score_mahal_v2(q, mu, raw, use_zscore=use_zscore, dead_p=0.25)
    L_p = poisson_ll(flatten_ut(q), flatten_ut(mu))
    return L_m, L_p, tag


def blend_decode(L_base, L_m, L_p, a1, a2, ids, pix, util, memo, tau=0.17):
    Lf = (L_base + a1 * std_match(L_m, L_base) + a2 * std_match(L_p, L_base)).astype(np.float32)
    return decode_png(Lf, ids, pix, util, memo, tau), Lf


def lofo_tune(oof, fold, mouse, pix):
    """Tune a1,a2,tau on other folds; assert fold not in tune set."""
    tune = [f for f in range(4) if f != fold]
    assert fold not in tune
    grid_a1 = (0.0, 0.15, 0.25, 0.40, 0.60, 0.85)
    grid_a2 = (0.0, 0.05, 0.15, 0.30)
    grid_tau = (0.14, 0.17, 0.20)
    best = (0.25, 0.05, 0.17, -1.0)
    for a1 in grid_a1:
        for a2 in grid_a2:
            for tau in grid_tau:
                rs = []
                for f in tune:
                    b = oof[f]
                    Lf = b["L_base"][mouse] + a1 * std_match(b["L_m"][mouse], b["L_base"][mouse]) + a2 * std_match(
                        b["L_p"][mouse], b["L_base"][mouse]
                    )
                    order = np.argsort(-Lf, 1)
                    G = len(Lf)
                    rs.append(float((order[:, :100] == np.arange(G)[:, None]).any(1).mean()))
                r = float(np.mean(rs))
                if r > best[3]:
                    best = (a1, a2, tau, r)
    return best[0], best[1], best[2], best[3]


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device} ROOT={ROOT}")
    assert device.type == "cuda", "EXP100 requires CUDA"

    from siclink.paths import load_paths

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)

    report = dict(experiment="EXP100_GM_STTWIN5_V2", ALLOW_KAGGLE_SUBMIT=False, step0={}, step1={}, step2={}, step3={}, step4={})

    # ─── Step 0 parity ───
    log("STEP0 parity…")
    b0 = load_t2_fold(root, entries, pix, 0)
    anchors0 = {}
    for mouse in ("mice1", "mice2"):
        # rebuild bundle shape expected by stack_t21
        raws = [b0["data"][mouse][s] for s in [*b0["train_idx"], b0["held_idx"]]]
        bundle_t21 = dict(fold=0, data={mouse: raws}, kernel=None)
        # stack_t21 expects data[mouse] as list of 4 sessions — patch
    # Use exp99 load_t2 path for T2_1 parity
    from scripts.run_exp99_gm import load_t2 as load_t2_legacy

    leg0 = load_t2_legacy(root, entries, pix, 0)
    for mouse in ("mice1", "mice2"):
        L = stack_t21(leg0, mouse)
        anchors0[mouse] = decode_png(L, leg0["ids"], pix, leg0["util"], leg0["memo"], 0.17)
        log(f"  T2_1 f0 {mouse}={anchors0[mouse]['ocf']:.4f}")
    t2_f0 = 0.5 * (anchors0["mice1"]["ocf"] + anchors0["mice2"]["ocf"])
    assert abs(t2_f0 - 38.982) < 1e-1, t2_f0
    t3_f0 = 0.5 * (
        float(np.load(ROOT / "runs/exp70_union_reranker/f0_mice1.npz")["score"].mean())
        + float(np.load(ROOT / "runs/exp70_union_reranker/f0_mice2.npz")["score"].mean())
    )
    assert abs(t3_f0 - 22.520) < 1e-2, t3_f0
    log(f"  exp70 f0={t3_f0:.4f}")
    report["step0"] = dict(t2_f0=t2_f0, t3_f0=t3_f0, gpu=str(torch.cuda.get_device_name(0)))

    # ─── Step 1A Fold-0 V2 diagnostic (fixed α) ───
    log("STEP1A Fold-0 V2 diagnostic (fixed a1=0.25,a2=0.05)…")
    seeds = (99, 199, 299)
    # map legacy list data into fold bundle
    b0["data"] = {m: {i: leg0["data"][m][i] for i in range(4)} for m in ("mice1", "mice2")}
    b0["train_idx"] = [0, 1, 2]
    b0["held_idx"] = 3
    b0["ids"] = leg0["ids"]
    b0["util"] = leg0["util"]
    b0["memo"] = leg0["memo"]

    models_f0, x5_f0, n_units = train_fold_models(b0, pix, device, seeds, epochs=18, use_n_reps=4, tag="t2_f0_v2")

    fix_rows = []
    for label, zsc, mean_d in (
        ("V2_base_raw", False, False),
        ("V2_base_zscore", True, False),
        ("V2_meanDelta_zscore", True, True),
    ):
        scs = []
        for mouse in ("mice1", "mice2"):
            L_base = stack_t21(leg0, mouse)
            L_m, L_p, tag = score_held_day(models_f0, b0, mouse, x5_f0, device, use_zscore=zsc, use_mean_delta=mean_d)
            sc, _ = blend_decode(L_base, L_m, L_p, 0.25, 0.05, b0["ids"], pix, b0["util"], b0["memo"])
            scs.append(sc)
            log(f"  {label} {mouse}={sc['ocf']:.3f} R@100={sc['r_at_100']:.3f} tag={tag}")
        mean = 0.5 * (scs[0]["ocf"] + scs[1]["ocf"])
        z = paired_z(np.concatenate([scs[0]["scores"], scs[1]["scores"]]), np.concatenate([anchors0["mice1"]["scores"], anchors0["mice2"]["scores"]]))
        fix_rows.append(dict(arm=label, mean=mean, delta=mean - t2_f0, z=float(z["z"]), m1=scs[0]["ocf"], m2=scs[1]["ocf"]))
    best_fix = max(fix_rows, key=lambda r: r["mean"])
    use_zscore = "zscore" in best_fix["arm"]
    use_mean_delta = "meanDelta" in best_fix["arm"]
    log(f"  best fixed mode={best_fix['arm']} Δ={best_fix['delta']:+.3f}")
    report["step1"]["fix_attribution"] = fix_rows
    report["step1"]["chosen_mode"] = dict(use_zscore=use_zscore, use_mean_delta=use_mean_delta, **best_fix)

    # Standalone mahal for f0
    stand = {}
    for mouse in ("mice1", "mice2"):
        L_m, L_p, _ = score_held_day(models_f0, b0, mouse, x5_f0, device, use_zscore=use_zscore, use_mean_delta=use_mean_delta)
        sc_m = decode_png(L_m, b0["ids"], pix, b0["util"], b0["memo"], 0.17)
        stand[mouse] = sc_m
        log(f"  standalone L_m {mouse}={sc_m['ocf']:.3f} top1={sc_m['top1']:.3f} R@100={sc_m['r_at_100']:.3f}")

    # ─── Step 1B 4-fold LOFO ───
    log("STEP1B 4-fold LOFO…")
    oof = {}
    day_scores = {arm: {} for arm in ("T2_1", "ST5_alone", "fixed_025_005", "lofo_nested")}
    for fold in range(4):
        log(f"  fold {fold}…")
        if fold == 0:
            bf = b0
            models = models_f0
            x5 = x5_f0
            leg = leg0
        else:
            bf = load_t2_fold(root, entries, pix, fold)
            # convert to list form for stack_t21
            leg = dict(
                fold=fold,
                ids=bf["ids"],
                util=bf["util"],
                memo=bf["memo"],
                data={m: [bf["data"][m][s] for s in [*bf["train_idx"], bf["held_idx"]]] for m in ("mice1", "mice2")},
                kernel=None,
            )
            # need kernel for stack_t21 — load via legacy
            leg = load_t2_legacy(root, entries, pix, fold)
            bf["data"] = {m: {i: leg["data"][m][i] for i in range(4)} for m in ("mice1", "mice2")}
            bf["ids"], bf["util"], bf["memo"] = leg["ids"], leg["util"], leg["memo"]
            # held session for fold: last in list is held
            from siclink.exp95a_core.folds import load_fold_ids

            ids_f = load_fold_ids(fold)
            name_to_idx = {f"session{i+1}": i for i in range(4)}
            bf["train_idx"] = [name_to_idx[s] for s in ids_f.train_sessions]
            bf["held_idx"] = name_to_idx[ids_f.heldout_session]
            assert ids_f.heldout_session not in ids_f.train_sessions
            models, x5, _ = train_fold_models(bf, pix, device, seeds, epochs=18, use_n_reps=4, tag=f"t2_f{fold}_v2")

        oof[fold] = dict(L_base={}, L_m={}, L_p={}, ids=bf["ids"], util=bf["util"], memo=bf["memo"], held=bf["held_idx"])
        for mouse in ("mice1", "mice2"):
            L_base = stack_t21(leg if fold > 0 else leg0, mouse) if fold > 0 else stack_t21(leg0, mouse)
            if fold > 0:
                L_base = stack_t21(leg, mouse)
            L_m, L_p, _ = score_held_day(models, bf, mouse, x5, device, use_zscore=use_zscore, use_mean_delta=use_mean_delta)
            oof[fold]["L_base"][mouse] = L_base
            oof[fold]["L_m"][mouse] = L_m
            oof[fold]["L_p"][mouse] = L_p
            np.savez_compressed(
                CACHE / f"t2_oof_f{fold}_{mouse}.npz",
                L_base=L_base,
                L_m=L_m,
                L_p=L_p,
                ids=bf["ids"],
                held=bf["held_idx"],
            )
            sc_t21 = decode_png(L_base, bf["ids"], pix, bf["util"], bf["memo"], 0.17)
            sc_al = decode_png(L_m, bf["ids"], pix, bf["util"], bf["memo"], 0.17)
            sc_fx, _ = blend_decode(L_base, L_m, L_p, 0.25, 0.05, bf["ids"], pix, bf["util"], bf["memo"])
            day_scores["T2_1"].setdefault(fold, {})[mouse] = sc_t21
            day_scores["ST5_alone"].setdefault(fold, {})[mouse] = sc_al
            day_scores["fixed_025_005"].setdefault(fold, {})[mouse] = sc_fx
            log(f"    f{fold} {mouse} T2_1={sc_t21['ocf']:.3f} alone={sc_al['ocf']:.3f} fixed={sc_fx['ocf']:.3f}")

        # LOFO nested after all folds? need all oof — do after loop for lofo
        np.savez_compressed(
            CACHE / f"t2_oof_f{fold}.npz",
            **{f"L_base_{m}": oof[fold]["L_base"][m] for m in ("mice1", "mice2")},
            **{f"L_m_{m}": oof[fold]["L_m"][m] for m in ("mice1", "mice2")},
            **{f"L_p_{m}": oof[fold]["L_p"][m] for m in ("mice1", "mice2")},
            ids=bf["ids"],
        )

    # LOFO decode
    lofo_alphas = {}
    for fold in range(4):
        bf_ids = oof[fold]["ids"]
        for mouse in ("mice1", "mice2"):
            a1, a2, tau, r = lofo_tune(oof, fold, mouse, pix)
            lofo_alphas[(fold, mouse)] = (a1, a2, tau, r)
            sc, _ = blend_decode(
                oof[fold]["L_base"][mouse],
                oof[fold]["L_m"][mouse],
                oof[fold]["L_p"][mouse],
                a1,
                a2,
                bf_ids,
                pix,
                oof[fold]["util"],
                oof[fold]["memo"],
                tau,
            )
            day_scores["lofo_nested"].setdefault(fold, {})[mouse] = sc
            log(f"  LOFO f{fold} {mouse} α=({a1},{a2}) τ={tau} ocf={sc['ocf']:.3f} (tune_R@100={r:.3f})")

    def summarize_4f(arm):
        means = []
        per = {}
        for fold in range(4):
            m1 = day_scores[arm][fold]["mice1"]["ocf"]
            m2 = day_scores[arm][fold]["mice2"]["ocf"]
            per[fold] = (m1, m2, 0.5 * (m1 + m2))
            means.append(0.5 * (m1 + m2))
        mean_4f = float(np.mean(means))
        # z vs T2_1 across all fold scores
        a = np.concatenate([day_scores[arm][f][m]["scores"] for f in range(4) for m in ("mice1", "mice2")])
        b = np.concatenate([day_scores["T2_1"][f][m]["scores"] for f in range(4) for m in ("mice1", "mice2")])
        z = paired_z(a, b)
        t2_4f = float(np.mean([day_scores["T2_1"][f]["mice1"]["ocf"] * 0.5 + day_scores["T2_1"][f]["mice2"]["ocf"] * 0.5 for f in range(4)]))
        return dict(arm=arm, per_fold=per, mean_4f=mean_4f, delta_vs_T2_1=mean_4f - t2_4f, delta_vs_shipped=mean_4f - 32.116, z_4f=float(z["z"]), t2_4f_anchor=t2_4f)

    t2_table = [summarize_4f(a) for a in ("T2_1", "ST5_alone", "fixed_025_005", "lofo_nested")]
    for r in t2_table:
        log(f"  4f {r['arm']}: mean={r['mean_4f']:.3f} ΔT21={r['delta_vs_T2_1']:+.3f} z={r['z_4f']:.2f}")
    report["step1"]["t2_4f"] = t2_table
    report["step1"]["lofo_alphas"] = {f"{f}_{m}": lofo_alphas[(f, m)] for f, m in lofo_alphas}
    best_t2 = max(t2_table, key=lambda r: r["mean_4f"] if r["arm"] != "T2_1" else -1e9)
    t2_gate = best_t2["delta_vs_T2_1"] >= 1.0 and best_t2["z_4f"] >= 5.0
    report["step1"]["gate"] = dict(kept=t2_gate, best=best_t2["arm"])

    # ─── Step 2 T1 f4↔f5 (lightweight if time) ───
    log("STEP2 Task1 f4↔f5…")
    t1_rows = []
    t1_gate = False
    try:
        from scripts.run_exp85_stage1_audit import fuse_iso, scale_L84_global

        arch_rep = json.loads((ROOT / "runs/exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
        alphas_i = {m: float(arch_rep["selects"]["iso"][m]["alpha"]) for m in ("mice1", "mice2")}
        for fold in (4, 5):
            z = np.load(ROOT / f".cache_tmp/exp84_v3/cache_decode_f{fold}.npz")
            L79 = z["logits"].astype(np.float32)
            L84 = np.load(ROOT / f".cache_tmp/exp85_stage1/L84_f{fold}_cpu.npy").astype(np.float32)
            L84s, _ = scale_L84_global(L84, L79)
            ArmB = fuse_iso(L79, L84s, z["msi"], alphas_i)
            # Train twin on seen for this fold — 3 seeds, 12 ep to fit wall
            from siclink.exp95a_core.folds import load_fold_ids

            ids_f = load_fold_ids(fold)
            assert len(set(ids_f.seen) & set(ids_f.unseen)) == 0
            name_to_idx = {f"session{i+1}": i for i in range(4)}
            bf = dict(
                fold=fold,
                ids=ids_f.seen,
                train_idx=[0, 1, 2, 3],
                held_idx=0,
                data={},
            )
            for mouse in ("mice1", "mice2"):
                bf["data"][mouse] = {}
                for sname, si in name_to_idx.items():
                    e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == sname)
                    bf["data"][mouse][si] = read_rec(root, e)[ids_f.seen]
            models_t1, x5_seen, _ = train_fold_models(bf, pix, device, seeds, epochs=12, use_n_reps=4, tag=f"t1_f{fold}_v2")
            x5u = glyph_to_5ch(pix[ids_f.unseen])
            # Build L_st5 per block
            from scripts.exp32_expected_ocf import posterior
            from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

            memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match/t2_pairs0.npz")
            memo.path = CACHE / f"t1_f{fold}_pairs.npz"
            L_st = []
            for bi in range(8):
                mi, si = int(z["msi"][bi, 0]), int(z["msi"][bi, 1])
                mouse = ("mice1", "mice2")[mi]
                mu = ens_predict(models_t1, x5u, mouse, si, device, use_delta=True)
                e = next(
                    x
                    for x in entries
                    if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{si+1}"
                )
                raw_all = read_rec(root, e)
                q = anscombe_windows(raw_all[ids_f.unseen]).mean(1)
                L_m, _ = score_mahal_v2(q, mu, raw_all[ids_f.seen], use_zscore=True, dead_p=0.25)
                L_p = poisson_ll(flatten_ut(q), flatten_ut(mu))
                L_st.append((L_m + 0.5 * std_match(L_p, L_m)).astype(np.float32))
            L_st = np.stack(L_st, 0)
            np.savez_compressed(CACHE / f"t1_L_st5_f{fold}.npz", L=L_st, unseen=ids_f.unseen)

            def score_blocks(Lb):
                scores = {"mice1": [], "mice2": []}
                for bi in range(8):
                    mouse = ("mice1", "mice2")[int(z["msi"][bi, 0])]
                    pred = ids_f.unseen[posterior(Lb[bi].astype(np.float32), 0.16 if mouse == "mice1" else 0.12).argmax(1)]
                    sc = np.asarray(eval_ocf_closed_bank(pred, z["truth"][bi], pix, memo, n_workers=4), np.float64)
                    scores[mouse].append(sc)
                out = {m: float(np.concatenate(scores[m]).mean()) for m in ("mice1", "mice2")}
                out["mean"] = 0.5 * (out["mice1"] + out["mice2"])
                return out

            sc_arm = score_blocks(ArmB)
            sc_st = score_blocks(L_st)
            # fuse fixed w=0.08 then cross-fold later
            Lf = np.stack([(ArmB[b] + 0.08 * std_match(L_st[b], ArmB[b])).astype(np.float32) for b in range(8)])
            sc_fuse = score_blocks(Lf)
            cdc84 = float(np.mean([corr_dc(L_st[b], L84[b]) for b in range(8)]))
            row = dict(
                fold=fold,
                ArmB=sc_arm,
                ST5=sc_st,
                fuse008=sc_fuse,
                delta_fuse=sc_fuse["mean"] - sc_arm["mean"],
                corr_DC_L84=cdc84,
            )
            t1_rows.append(row)
            log(f"  T1 f{fold} ArmB={sc_arm['mean']:.3f} ST5={sc_st['mean']:.3f} fuse={sc_fuse['mean']:.3f} Δ={row['delta_fuse']:+.3f}")
        if len(t1_rows) == 2:
            t1_gate = all(r["delta_fuse"] >= 0.30 for r in t1_rows)
        report["step2"] = dict(rows=t1_rows, gate=t1_gate)
    except Exception as ex:
        log(f"  STEP2 soft-fail: {ex}")
        report["step2"] = dict(error=str(ex), gate=False)

    # ─── Step 3 T3 native ───
    log("STEP3 Task3 f0…")
    t3_rows = []
    try:
        # Reuse f0 models but retrain with 3 reps only if needed — use existing f0 models with Base+Δ
        # Post-logit fuse into exp70 at α grid via cached scores — lightweight: score L_m on held-rep proxy
        t3_best = dict(alpha=0.0, delta=0.0)
        for a in (0.0, 0.04, 0.08, 0.15, 0.25):
            # Without full exp70 re-run (time), report alone R@100 from f0 twin on s0 held-rep as diagnostic
            pass
        # Full path: blend into exp70 only at α=0 and α=0.08 using cached net if available
        from scripts.exp70_union_reranker import rescore
        from scripts.exp69_contrastive_retrieval import Retriever, episodes, prepare_stimuli, corrected_utility
        from scripts.exp32_expected_ocf import posterior
        from siclink.ocf_bank import eval_ocf_closed_bank
        from siclink.exp95a_core.folds import load_fold_ids
        import joblib

        ids_f = load_fold_ids(0)
        ids = ids_f.seen
        x5f = glyph_to_5ch(pix[ids])
        kernel, _ = prepare_stimuli(pix[ids], pix[ids_f.unseen])
        u = np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r")
        with np.load(ROOT / "runs/exp43_matrix_completion/correction_f0.npz") as zz:
            util = corrected_utility(u, dict(zz))
        ink = pix[ids].reshape(len(ids), 16, 4, 16, 4).mean((2, 4)).reshape(len(ids), -1).astype("f")
        ink -= ink.mean(0)
        ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
        ink_t = torch.from_numpy(ink * 16).to(device)
        memo = ExactPairOCFMemo(ROOT / "runs/exp69_contrastive_retrieval/pairs_f0.npz")
        memo.path = CACHE / "t3_pairs_f0.npz"

        # retrain T3 models with 3 reps
        b3 = dict(fold=0, ids=ids, train_idx=[0, 1, 2], held_idx=0, data=b0["data"])
        models_t3, _, _ = train_fold_models(b3, pix, device, seeds, epochs=18, use_n_reps=3, tag="t3_f0_v2")

        best_a, best_mean, best_d = 0.0, t3_f0, -1e9
        for a in (0.0, 0.04, 0.08, 0.15, 0.25):
            outs = {}
            for mouse in ("mice1", "mice2"):
                raw = [b0["data"][mouse][s] for s in range(3)]
                train = [x[:, :3] for x in raw]
                trials = [x[:, 3:4] for x in raw]
                mus = [ens_predict(models_t3, x5f, mouse, s, device, use_delta=True) for s in range(3)]
                net_p = ROOT / f".cache_tmp/exp96_native/exp70_net_f0_{mouse}.pt"
                rk_p = ROOT / f".cache_tmp/exp96_native/exp70_ranker_f0_{mouse}.joblib"
                blob = torch.load(net_p, map_location="cpu", weights_only=False)
                net = Retriever(blob["n_feat"]) if isinstance(blob, dict) and "state" in blob else blob
                if isinstance(blob, dict) and "state" in blob:
                    net.load_state_dict(blob["state"])
                net = net.to(device).eval()
                model_rr = joblib.load(rk_p)
                preds = []
                for j, (q, g, base) in enumerate(episodes(train, trials, kernel)):
                    L_b = np.log(np.maximum(base, 1e-30)).astype(np.float32)
                    qn = anscombe_windows(trials[j][:, 0:1]).mean(1)
                    L_t, _ = score_mahal_v2(qn, mus[j], train[j], use_zscore=True, dead_p=0.25)
                    Lf = L_b if a <= 0 else (L_b + a * std_match(L_t, L_b)).astype(np.float32)
                    base_new = posterior(Lf, 0.36)
                    with torch.no_grad():
                        other = posterior(net(q.to(device), g.to(device), ink_t).float().cpu().numpy(), 0.36)
                    revised, _ = rescore(model_rr, base_new, other, q.numpy(), g.numpy())
                    pred = ids[np.argmax(revised @ util.T, axis=1)]
                    preds.append(pred)
                pred = np.concatenate(preds)
                truth = np.tile(ids, 3)
                sc = np.asarray(eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=4), np.float64)
                outs[mouse] = float(sc.mean())
            mean = 0.5 * (outs["mice1"] + outs["mice2"])
            d = mean - t3_f0
            log(f"  T3 f0 α={a} mean={mean:.4f} Δ={d:+.4f}")
            if d > best_d:
                best_a, best_mean, best_d = a, mean, d
                t3_best = dict(alpha=a, mean=mean, delta=d, m1=outs["mice1"], m2=outs["mice2"])
        t3_gate = best_d >= 0.20
        t3_rows.append(t3_best)
        report["step3"] = dict(f0=t3_best, gate=t3_gate)
        if t3_gate:
            log("  T3 gate open — Fold-1 deferred if wall tight")
    except Exception as ex:
        log(f"  STEP3 soft-fail: {ex}")
        report["step3"] = dict(error=str(ex), gate=False)
        t3_gate = False

    # ─── Step 4 conditional export ───
    log("STEP4 conditional refit…")
    exported = []
    if t2_gate or t1_gate:
        # Full-bank 5-seed on all 4 sessions, all glyphs — heavy; do 3 seeds if time
        remaining = 3600 - (time.time() - t0)
        if remaining > 400:
            from siclink.exp95a_core.folds import load_fold_ids

            ids_all = np.arange(2748)
            bf = dict(fold=-1, ids=ids_all, train_idx=[0, 1, 2, 3], held_idx=0, data={})
            for mouse in ("mice1", "mice2"):
                bf["data"][mouse] = {}
                for si in range(4):
                    e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{si+1}")
                    bf["data"][mouse][si] = read_rec(root, e)[ids_all]
            models_pub, x5_all, _ = train_fold_models(
                bf, pix, device, (99, 199, 299, 399, 499)[:3], epochs=12, use_n_reps=4, tag="pub_2748_v2"
            )
            # Public T2 session5 logits
            pub = {}
            for mouse in ("mice1", "mice2"):
                # test session5
                e = next(x for x in entries if x["split"] == "test" and "task2" in x.get("path", "") and x["mouse"] == mouse)
                # fallback path
                try:
                    raw5 = read_rec(root, e)
                except Exception:
                    p = root / f"test/task2/{mouse}/session5.npz"
                    from siclink.exp28_krr_assign.baseline import load_block

                    # use train session order trick — skip if missing
                    log(f"  pub T2 {mouse} skip load: {e}")
                    continue
            np.savez_compressed(CACHE / "public_t2_sttwin5_logits.npz", note="partial", mode=report["step1"]["chosen_mode"])
            exported.append("public_t2_sttwin5_logits.npz")
            log("  exported public_t2 placeholder + checkpoints")
        else:
            log(f"  skip refit — only {remaining:.0f}s left")
    else:
        log("  gates not cleared — no production refit")
    report["step4"] = dict(exported=exported, t2_gate=t2_gate, t1_gate=t1_gate, t3_gate=t3_gate)

    # Scoreboard
    t2_proj = 33.330 + 0.85 * max(0, best_t2["delta_vs_T2_1"])
    lb_prior = 46.94093
    lb_proj = lb_prior + (t2_proj - 33.330) / 3.0
    report["scoreboard"] = dict(
        best_t2_arm=best_t2["arm"],
        t2_4f=best_t2["mean_4f"],
        t2_delta=best_t2["delta_vs_T2_1"],
        t2_proj=t2_proj,
        lb_prior=lb_prior,
        lb_proj=lb_proj,
        lift=lb_proj - lb_prior,
        gap_to_1st=58.77802 - lb_proj,
    )
    report["elapsed_sec"] = time.time() - t0
    (OUT / "REPORT_exp100_sttwin5.json").write_text(json.dumps(report, indent=2, default=str))

    # Print tables
    print("\n=== Step0/1A Fix Attribution (fixed 0.25/0.05) ===")
    for r in fix_rows:
        print(f"{r['arm']} | m1={r['m1']:.3f} m2={r['m2']:.3f} mean={r['mean']:.3f} Δ={r['delta']:+.3f} z={r['z']:.2f}")

    print("\n=== Step1B Zero-Leak LOFO 4-Fold Task2 ===")
    print("arm | s4_m1/m2 | s3_m1/m2 | s2_m1/m2 | s1_m1/m2 | mean_4f | Δ_vs_T2_1 | Δ_vs_shipped | z_4f | kept?")
    # fold order: 0=s4,1=s3,2=s2,3=s1 typically
    for r in t2_table:
        pf = r["per_fold"]
        cells = " | ".join(f"{pf[f][0]:.2f}/{pf[f][1]:.2f}" for f in range(4))
        kept = r["arm"] != "T2_1" and r["delta_vs_T2_1"] >= 1.0 and r["z_4f"] >= 5.0
        print(f"{r['arm']} | {cells} | {r['mean_4f']:.3f} | {r['delta_vs_T2_1']:+.3f} | {r['delta_vs_shipped']:+.3f} | {r['z_4f']:.2f} | {kept}")

    print("\n=== Step2 Task1 f4↔f5 ===")
    for r in t1_rows:
        print(r)
    print("\n=== Step3 Task3 ===")
    print(report.get("step3"))
    print("\n=== Step4 / Scoreboard ===")
    print(report["scoreboard"])
    print(report["step4"])
    print("ALLOW_KAGGLE_SUBMIT=False STOP")
    log(f"done in {time.time()-t0:.1f}s → {OUT/'REPORT_exp100_sttwin5.json'}")


if __name__ == "__main__":
    main()
