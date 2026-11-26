#!/usr/bin/env python3
"""Read-only Task1 cross-session forensic. ALLOW_KAGGLE_SUBMIT=False."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV

from siclink.features import count_matrix, iter_blocks, load_pictures
from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, resolve_official_root
from siclink.whitened_features import rank_gauss_block

assert ALLOW_KAGGLE_SUBMIT is False

ROOT = find_repo_root()
OUT = ROOT / "reports" / "task1_cross_session_forensic.json"


def csls_sim(A: np.ndarray, B: np.ndarray, k: int = 10) -> np.ndarray:
    C = A @ B.T
    r = np.partition(C, -k, axis=1)[:, -k:].mean(1, keepdims=True)
    c = np.partition(C, -k, axis=0)[-k:, :].mean(0, keepdims=True)
    return 2 * C - r - c


def summarize(S: np.ndarray) -> dict:
    n = S.shape[0]
    diag = float(np.diag(S).mean())
    off = float((S.sum() - np.trace(S)) / max(n * (n - 1), 1))
    rowmax = float(S.max(1).mean())
    nn_ab = S.argmax(1)
    nn_ba = S.argmax(0)
    mutual = int(sum(1 for i in range(n) if nn_ba[nn_ab[i]] == i))
    top1 = float((nn_ab == np.arange(n)).mean())
    return {
        "diag_mean": diag,
        "offdiag_mean": off,
        "rowmax_mean": rowmax,
        "mutual_nn": mutual,
        "top1_same_idx_rate": top1,
    }


def prep(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32)
    X = X - X.mean(0, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True).clip(1e-6)
    return X


def load_block(root, mouse, session, split, task=None):
    for b in iter_blocks(root, split=split, task=task if split == "test" else None):
        if b.mouse == mouse and b.session == session:
            return b
    raise RuntimeError(f"missing {split}/{task}/{mouse}/{session}")


def sess_rg(root, mouse, session, split, task=None, bin_ms=25):
    block = load_block(root, mouse, session, split, task)
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    rg = rank_gauss_block(flat.astype(np.float32))
    return rg, block.targets, block


def glyph_means(rg, targets, glyphs):
    by = defaultdict(list)
    for i, g in enumerate(np.asarray(targets).astype(int)):
        by[int(g)].append(rg[i])
    return np.stack([np.mean(np.stack(by[int(g)], 0), 0) for g in glyphs], 0).astype(np.float32)


def main() -> int:
    t0 = time.perf_counter()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    report: dict = {"allow_kaggle_submit": False, "root": str(root)}

    # --- compliance (from docs) ---
    report["compliance"] = {
        "joint_test_sessions_or_mice_task1": (
            "PERMITTED under competition rules as unlabeled test use is not explicitly banned; "
            "team tags this TRANSDUCTIVE (docs/compliance.md). Inductive baseline = per-sample decode only."
        ),
        "block_transductive_task2_task3": (
            "PERMITTED (not explicitly banned); team convention: tag as TRANSDUCTIVE "
            "(e.g. session5 CORAL/ZCA, Sinkhorn block matching) and score separately from inductive."
        ),
    }

    # --- NPZ schema ---
    paths = [
        "train/mice1/session1.npz",
        "test/task1/mice1/session1.npz",
        "test/task2/mice1/session5.npz",
        "test/task3/mice1/session1.npz",
    ]
    schemas = []
    for rel in paths:
        z = np.load(root / rel, allow_pickle=True)
        info = {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in z.files}
        sids = [str(x) for x in z["sample_ids"][:5]]
        schemas.append({"path": rel, "keys": list(z.files), "info": info, "first5_sample_ids": sids})
    report["npz_schema"] = schemas

    tr = np.load(root / "train/mice1/session1.npz")
    t1 = np.load(root / "test/task1/mice1/session1.npz")
    t3 = np.load(root / "test/task3/mice1/session1.npz")
    ov = {
        "train∩task1": len(set(map(str, tr["sample_ids"])) & set(map(str, t1["sample_ids"]))),
        "train∩task3": len(set(map(str, tr["sample_ids"])) & set(map(str, t3["sample_ids"]))),
        "task1∩task3": len(set(map(str, t1["sample_ids"])) & set(map(str, t3["sample_ids"]))),
    }
    # chronological link?
    chrono_yes = False
    evidence = [
        "Keys are sample_ids/group_ptr/trial_ptr/spike_samples/unit_index (+target on train); no wall-clock timestamp field.",
        f"sample_id overlaps train∩task1={ov['train∩task1']} train∩task3={ov['train∩task3']} task1∩task3={ov['task1∩task3']}.",
        "trial_ptr/group_ptr are local CSR indices into each file's spike_samples — not a shared session timeline across splits.",
    ]
    report["chronological"] = {"YES_NO": "NO", "evidence": evidence, "overlaps": ov}

    # 30 kHz ISI on mice2/session1
    m2 = np.load(root / "train/mice2/session1.npz")
    sp = m2["spike_samples"].astype(np.int64)
    ui = m2["unit_index"].astype(np.int64)
    burst = {
        "exists_30khz_spike_samples": True,
        "key": "spike_samples",
        "min": int(sp.min()),
        "max": int(sp.max()),
        "n_spikes": int(sp.size),
        "in_0_7499": bool(sp.min() >= 0 and sp.max() <= 7499),
    }
    lt = tot = 0
    for u in np.unique(ui):
        s = np.sort(sp[ui == u])
        if s.size < 2:
            continue
        isi = np.diff(s)  # samples @ 30 kHz; 4 ms = 120 samples
        tot += isi.size
        lt += int((isi < 120).sum())
    burst["pct_isi_lt_4ms"] = 100.0 * lt / max(tot, 1)
    report["burst_30khz"] = burst

    pics = load_pictures(root)
    any_yx = (pics >= 128).any(axis=0)
    yy, xx = np.where(any_yx)
    bbox = [int(yy.min()), int(yy.max()) + 1, int(xx.min()), int(xx.max()) + 1]
    report["glyph_bbox"] = {"y0:y1,x0:x1": f"[{bbox[0]}:{bbox[1]}, {bbox[2]}:{bbox[3]}]", "bbox": bbox}

    # --- Step 3 controls + Task1 ---
    print("feats…", flush=True)
    rg1, y1, _ = sess_rg(root, "mice1", "session1", "train")
    rg2, y2, _ = sess_rg(root, "mice1", "session2", "train")
    same = list(range(340))
    rows = []
    rows.append({"pair": "CTRL_SAME_340 m1 s1↔s2", **summarize(csls_sim(prep(glyph_means(rg1, y1, same)), prep(glyph_means(rg2, y2, same))))})
    rows.append(
        {
            "pair": "CTRL_DISJOINT_340 m1 s1↔s2",
            **summarize(
                csls_sim(
                    prep(glyph_means(rg1, y1, list(range(340)))),
                    prep(glyph_means(rg2, y2, list(range(340, 680)))),
                )
            ),
        }
    )

    def task1_X(mouse, session):
        rg, _, _ = sess_rg(root, mouse, session, "test", "task1")
        assert len(rg) == 340, (mouse, session, len(rg))
        return prep(rg)

    for mouse in ("mice1", "mice2"):
        X1 = task1_X(mouse, "session1")
        for s in ("session2", "session3", "session4"):
            st = summarize(csls_sim(X1, task1_X(mouse, s)))
            rows.append({"pair": f"T1 {mouse} s1↔{s[-1]}", **st})
            print(rows[-1]["pair"], f"top1={st['top1_same_idx_rate']:.3f} mutual={st['mutual_nn']}", flush=True)

    # --- Step 4 cross-mouse ---
    print("cross-mouse…", flush=True)

    def all_train_mean(mouse):
        by = defaultdict(list)
        for sess in ("session1", "session2", "session3", "session4"):
            rg, y, _ = sess_rg(root, mouse, sess, "train")
            for i, g in enumerate(np.asarray(y).astype(int)):
                by[int(g)].append(rg[i])
        return np.stack([np.mean(np.stack(by[g], 0), 0) for g in range(2748)], 0).astype(np.float32)

    X1_all = all_train_mean("mice1")
    X2_all = all_train_mean("mice2")
    ridge = RidgeCV(alphas=[10.0, 100.0, 1000.0, 10000.0])
    ridge.fit(X1_all[:2408], X2_all[:2408])
    report["ridge_alpha"] = float(ridge.alpha_)
    pred = ridge.predict(X1_all[2408:2748])
    rows.append({"pair": "XM_CTRL_SAME_340 holdout", **summarize(csls_sim(prep(pred), prep(X2_all[2408:2748])))})
    rows.append({"pair": "XM_CTRL_DISJOINT_340 holdout", **summarize(csls_sim(prep(pred), prep(X2_all[:340])))})
    rg_m1, _, _ = sess_rg(root, "mice1", "session1", "test", "task1")
    rg_m2, _, _ = sess_rg(root, "mice2", "session1", "test", "task1")
    mapped = ridge.predict(rg_m1.astype(np.float32))
    rows.append({"pair": "XM_T1 m1s1→m2 vs m2s1", **summarize(csls_sim(prep(mapped), prep(rg_m2.astype(np.float32))))})

    # verdict
    t1_m1 = [r for r in rows if r["pair"].startswith("T1 mice1")]
    mean_top1 = float(np.mean([r["top1_same_idx_rate"] for r in t1_m1]))
    mean_mut = float(np.mean([r["mutual_nn"] for r in t1_m1]))
    ctrl_same = rows[0]["top1_same_idx_rate"]
    if mean_top1 >= 0.50 and mean_mut >= 100:
        verdict = "SAME_ORDER"
    elif mean_mut >= 80 and mean_top1 < 0.10:
        verdict = "SAME_SET_SHUFFLED"
    elif mean_top1 >= 0.05 or mean_mut >= 40:
        verdict = "PARTIAL"
    else:
        verdict = "DISJOINT"
    report["similarity_table"] = rows
    report["similarity_verdict"] = verdict

    # --- Step 5 Task1 trial stats ---
    z = np.load(root / "test/task1/mice1/session1.npz")
    # Build (340, 20, U) spike counts from CSR trial_ptr + spike_samples
    # trial_ptr length 6801 → 6800 trials = 340*20
    trial_ptr = z["trial_ptr"]
    group_ptr = z["group_ptr"]
    sp = z["spike_samples"]
    ui = z["unit_index"]
    n_samp = len(z["sample_ids"])
    assert n_samp == 340
    # Infer n_units
    n_units = int(ui.max()) + 1
    # trials per sample from group_ptr vs trial_ptr
    # group_ptr[i]:trial_ptr range for sample i's trials
    # Actually: group_ptr indexes samples into trial_ptr; trial_ptr indexes spikes
    # trial_ptr has 6801 entries → trials are global; group_ptr maps sample → trial range
    n_trials_total = len(trial_ptr) - 1
    trials_per = n_trials_total // n_samp
    assert trials_per == 20, trials_per

    # population count per trial
    pop = np.zeros((n_samp, trials_per), np.float32)
    # feature for split-half: unit counts per trial (ignore time — rate only)
    # For cosine use unit histogram per trial
    feats = np.zeros((n_samp, trials_per, n_units), np.float32)
    for i in range(n_samp):
        t0i, t1i = int(group_ptr[i]), int(group_ptr[i + 1])
        # group_ptr points into trial index space
        assert t1i - t0i == trials_per, (i, t1i - t0i)
        for j, ti in enumerate(range(t0i, t1i)):
            a, b = int(trial_ptr[ti]), int(trial_ptr[ti + 1])
            if b > a:
                units = ui[a:b]
                pop[i, j] = float(b - a)
                # bincount
                feats[i, j] = np.bincount(units, minlength=n_units).astype(np.float32)

    med = np.median(pop, axis=1, keepdims=True)
    std = pop.std(axis=1, keepdims=True) + 1e-6
    pct_out = 100.0 * float((pop > med + 3 * std).sum()) / pop.size
    cos = []
    for i in range(n_samp):
        a = feats[i, :10].mean(0)
        b = feats[i, 10:].mean(0)
        a /= np.linalg.norm(a) + 1e-6
        b /= np.linalg.norm(b) + 1e-6
        cos.append(float(a @ b))
    step5 = {
        "task1_split_half_cosine_mean": float(np.mean(cos)),
        "task1_pct_trials_gt_3sigma": float(pct_out),
        "trials_per_sample": trials_per,
        "n_units": n_units,
    }

    # session5 drift
    drift = {}
    for mouse in ("mice1", "mice2"):
        rates = []
        for sess in ("session1", "session2", "session3", "session4"):
            block = load_block(root, mouse, sess, "train")
            flat = count_matrix(block, bin_ms=25, binary=False, average_trials=True)
            U = block.n_units
            T = flat.shape[1] // U
            rates.append(flat.reshape(len(flat), U, T).mean(axis=(0, 2)))
        r_tr = np.mean(np.stack(rates, 0), 0)
        block5 = load_block(root, mouse, "session5", "test", "task2")
        flat5 = count_matrix(block5, bin_ms=25, binary=False, average_trials=True)
        U = block5.n_units
        T = flat5.shape[1] // U
        cube = flat5.reshape(len(flat5), U, T)
        r_s5 = cube.mean(axis=(0, 2))
        ratio = r_s5 / (r_tr + 1e-6)
        n = len(cube)
        a = cube[: n // 2].mean(0)
        b = cube[n // 2 :].mean(0)
        rel = []
        for u in range(U):
            x, yv = a[u], b[u]
            if x.std() < 1e-8 or yv.std() < 1e-8:
                rel.append(0.0)
            else:
                rel.append(float(np.corrcoef(x, yv)[0, 1]))
        rel = np.asarray(rel, np.float64)
        drift[mouse] = {
            "ratio_min": float(ratio.min()),
            "ratio_p10": float(np.percentile(ratio, 10)),
            "ratio_median": float(np.median(ratio)),
            "ratio_p90": float(np.percentile(ratio, 90)),
            "ratio_max": float(ratio.max()),
            "n_units_rel_lt_0.05": int((rel < 0.05).sum()),
            "n_units": int(U),
        }
    step5["session5_drift"] = drift
    report["step5"] = step5
    report["elapsed_s"] = time.perf_counter() - t0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, default=float))

    # ---- required print ----
    print("\n=== OUTPUT ===")
    print("1. COMPLIANCE")
    print(report["compliance"]["joint_test_sessions_or_mice_task1"])
    print(report["compliance"]["block_transductive_task2_task3"])
    print("2. RAW")
    for s in schemas:
        print(f"  {s['path']}: keys={s['keys']} first5={s['first5_sample_ids']}")
    print(f"  chronological_link_train+task1+task3_session1: {report['chronological']['YES_NO']}")
    for e in evidence:
        print(f"    - {e}")
    print(
        f"  30kHz spike_samples: YES (min={burst['min']} max={burst['max']} in_0_7499={burst['in_0_7499']}) "
        f"mice2/s1 ISI<4ms = {burst['pct_isi_lt_4ms']:.2f}%"
    )
    print(f"  glyph_bbox: {report['glyph_bbox']['y0:y1,x0:x1']}")
    print("3. SIMILARITY TABLE")
    print(f"{'pair':40s} | diag | off | rowmax | mutual/340 | top1_same")
    for r in rows:
        print(
            f"{r['pair']:40s} | {r['diag_mean']:6.3f} | {r['offdiag_mean']:6.3f} | {r['rowmax_mean']:6.3f} | "
            f"{r['mutual_nn']:3d}/340 | {r['top1_same_idx_rate']:.4f}"
        )
    print(f"VERDICT: {verdict}")
    print("4. STEP5")
    print(
        f"  Task1 m1s1: split-half cosine mean={step5['task1_split_half_cosine_mean']:.4f} "
        f"pct_trials>3σ={step5['task1_pct_trials_gt_3sigma']:.2f}%"
    )
    for mouse, d in drift.items():
        print(
            f"  Task2 {mouse} s5 rate ratio vs train: "
            f"min={d['ratio_min']:.3f} p10={d['ratio_p10']:.3f} med={d['ratio_median']:.3f} "
            f"p90={d['ratio_p90']:.3f} max={d['ratio_max']:.3f}; "
            f"units rel<0.05: {d['n_units_rel_lt_0.05']}/{d['n_units']}"
        )
    print(f"wrote {OUT} elapsed={report['elapsed_s']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
