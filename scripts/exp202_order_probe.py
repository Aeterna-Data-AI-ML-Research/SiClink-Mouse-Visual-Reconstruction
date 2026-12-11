import numpy as np, sys
def counts(path, nu, t0, t1):
    z = np.load(path, allow_pickle=True)
    tp, s, u = z["trial_ptr"], z["spike_samples"], z["unit_index"]
    n = len(tp) - 1
    tri = np.repeat(np.arange(n), np.diff(tp))
    m = (s >= t0 * 30) & (s < t1 * 30)
    C = np.zeros((n, nu), np.float32)
    np.add.at(C, (tri[m], u[m]), 1)
    return C, z
for mouse, nu in (("mice1", 134), ("mice2", 78)):
    for ses in ("session1",):
        p = f"data/official_dataset/train/{mouse}/{ses}.npz"
        z0 = np.load(p, allow_pickle=True); assert len(z0["group_ptr"]) - 1 == len(z0["trial_ptr"]) - 1
        tg = z0["target"]
        # block structure: position of each glyph's occurrences
        first = {}
        blocks = np.array([i // 2748 for i in range(len(tg))])
        per_block_unique = [len(np.unique(tg[blocks == b])) for b in range(blocks.max() + 1)]
        print(mouse, ses, "rows", len(tg), "unique per 2748-block", per_block_unique)
        E, _ = counts(p, nu, 0, 40)      # early window of row n (pre-latency: carry-over of prev char)
        M, _ = counts(p, nu, 50, 150)    # main evoked window
        E = np.sqrt(E); M = np.sqrt(M)
        def loo_score(F, lab):
            # leave-one-out template correlation: corr(F[i], mean of F over other rows with same label) - same with shuffled labels
            Fz = (F - F.mean(0)) / (F.std(0) + 1e-6)
            S = np.zeros((lab.max() + 1, F.shape[1])); c = np.bincount(lab, minlength=lab.max() + 1)
            np.add.at(S, lab, Fz)
            T = (S[lab] - Fz) / np.maximum(c[lab] - 1, 1)[:, None]
            r = (Fz * T).sum(1) / (np.linalg.norm(Fz, axis=1) * np.linalg.norm(T, axis=1) + 1e-9)
            return r.mean()
        rng = np.random.default_rng(0)
        print("  main window vs own label   ", round(loo_score(M, tg), 4))
        print("  early window vs own label  ", round(loo_score(E, tg), 4))
        print("  early window vs PREV row label", round(loo_score(E[1:], tg[:-1]), 4))
        print("  early window vs NEXT row label", round(loo_score(E[:-1], tg[1:]), 4))
        print("  early window vs random label  ", round(loo_score(E, rng.permutation(tg)), 4))
print("---- persistence and order, all sessions")
for mouse, nu in (("mice1", 134), ("mice2", 78)):
    for ses in ("session1", "session2", "session3", "session4"):
        p = f"data/official_dataset/train/{mouse}/{ses}.npz"
        tg = np.load(p, allow_pickle=True)["target"]
        rng = np.random.default_rng(1)
        out = []
        for (a, b) in ((0, 20), (20, 40), (40, 60), (200, 225), (225, 250)):
            F = np.sqrt(counts(p, nu, a, b)[0])
            out.append(f"{a}-{b}ms own {loo_score(F, tg):+.4f} prev {loo_score(F[1:], tg[:-1]):+.4f} next {loo_score(F[:-1], tg[1:]):+.4f}")
        print(mouse, ses, " | ".join(out))
