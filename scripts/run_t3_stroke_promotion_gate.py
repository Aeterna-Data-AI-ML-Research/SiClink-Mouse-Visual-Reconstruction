"""Learn when to promote a stroke-map-only glyph within Task 3."""
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import run_t3_stroke_map as stroke
from scripts.exp69_contrastive_retrieval import Retriever
from scripts.exp70_union_reranker import design, episodes, inner_net, posterior, rescore
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT

OUT = stroke.RUNS / "t3_stroke_promotion_gate"
SPATIAL = stroke.RUNS / "t3_stroke_map_spatial"
EPOCH_RUN = stroke.RUNS / "t3_retriever_epochs"
SEED = 20703
N = 2408
ARMS = ("learned", "budget_probe")


def fitted_retriever(source, ink, fold, mouse, hold):
    p = EPOCH_RUN / f"f{fold}_{mouse}" / f"inner_repeat{hold+1}" / "epoch6.pt"
    if p.exists():
        state = torch.load(p, map_location="cpu", weights_only=True)
        net = Retriever(state["width"])
        net.load_state_dict(state["state"])
        return net.eval()
    return inner_net(source, ink, 1690 + 2*fold + int(mouse[-1]) + hold)


def load_stroke(path, width):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = stroke.StrokeMap(width)
    net.load_state_dict(state["model"])
    return net.eval()


def offer(exp70, stroke_p, utility):
    """One proposal in stroke top 100 and outside exp70 top 100, per query."""
    n = len(exp70)
    row = np.arange(n)
    old_top = np.argpartition(exp70, -100, axis=1)[:, -100:]
    stroke_top = np.argpartition(stroke_p, -100, axis=1)[:, -100:]
    inside = np.zeros(exp70.shape, dtype=bool)
    inside[row[:, None], old_top] = True
    allowed = ~inside[row[:, None], stroke_top]
    eligible = allowed.any(1)
    log_e = np.log(np.maximum(exp70, 1e-30))
    log_s = np.log(np.maximum(stroke_p, 1e-30))
    merit = log_s[row[:, None], stroke_top] + .25 * log_e[row[:, None], stroke_top]
    choice = stroke_top[row, np.argmax(np.where(allowed, merit, -np.inf), axis=1)]
    expected = exp70 @ utility.T
    incumbent = expected.argmax(1)
    best2 = np.partition(expected, -2, axis=1)[:, -2:]
    gap = best2[:, 1] - best2[:, 0]
    confidence = exp70.max(1)
    entropy = -(exp70 * log_e).sum(1)
    p_old, p_new = log_e[row, incumbent], log_e[row, choice]
    s_old, s_new = log_s[row, incumbent], log_s[row, choice]
    f = np.column_stack([
        confidence, entropy, gap, expected[row, incumbent],
        expected[row, incumbent] - expected[row, choice],
        p_old, p_new, s_old, s_new, s_new - s_old,
        utility[choice, incumbent], np.sum(np.sqrt(exp70 * stroke_p), axis=1),
    ])
    assert np.isfinite(f).all() and not inside[row, choice][eligible].any()
    dropped = old_top[row, exp70[row[:, None], old_top].argmin(1)]
    return dict(
        features=f.astype(np.float32), proposal=choice, baseline=incumbent, eligible=eligible,
        old_hit=inside[row, row], dropped=dropped, target=utility[choice, row] - utility[incumbent, row],
        stroke_hit=(stroke_top == row[:, None]).any(1),
    )


def nested_posteriors(blocks, seed):
    """Fit exp70's nine-feature logistic ranker on disjoint query glyphs in each rotation."""
    rng = np.random.default_rng(seed)
    groups = np.empty(N, dtype=int)
    groups[rng.permutation(N)] = np.arange(N) % 2
    training = [[], []]
    for q, g, base, other, _ in blocks:
        idx, valid, x = design(base, other, q, g)
        y = idx == np.arange(N)[:, None]
        keep = valid & (y | (rng.random(y.shape) < .07))
        for group in (0, 1):
            choose = keep & (groups[:, None] == group)
            training[group].append((x[choose], y[choose]))
    rankers = []
    for parts in training:
        features, labels = zip(*parts)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=350))
        model.fit(np.concatenate(features), np.concatenate(labels))
        rankers.append(model)
    for q, g, base, other, stroke_p in blocks:
        out = np.empty_like(base)
        for group in (0, 1):
            select = groups == group
            out[select] = rescore(rankers[1-group], base[select], other[select], q[select], g)[0]
        yield out, stroke_p


def inner_data(ctx, mouse, train, maps, folder):
    fold = ctx["f"]
    all_rotations = []
    for hold in range(3):
        cache = folder / f"inner{hold+1}.npz"
        if cache.exists():
            with np.load(cache) as data:
                all_rotations.append(dict(data))
            continue
        print(f"f{fold} {mouse}: inner repeat {hold+1}", flush=True)
        source = [np.delete(s, hold, axis=1) for s in train]
        ret = fitted_retriever(source, ctx["ink"], fold, mouse, hold)
        parts, query = [], []
        for session in train:
            features = stroke.neural_features(session).astype(np.float32)
            fit = np.delete(features, hold, axis=1)
            mean = fit.mean((0, 1))
            std = np.maximum(fit.std((0, 1)), .12)
            parts.append((fit - mean) / std)
            query.append((features[:, hold] - mean) / std)
        model_path = SPATIAL / f"f{fold}_{mouse}" / f"inner_repeat{hold+1}.pt"
        if model_path.exists():
            model = load_stroke(model_path, query[0].shape[1])
        else:
            model, _ = stroke.fit(parts, maps, SEED+100*fold+10*int(mouse[-1])+hold, stroke.EPOCHS, folder/f"stroke{hold+1}.pt")
        blocks = []
        with torch.no_grad():
            for day, (q, g, base) in enumerate(episodes(source, [s[:, hold:hold+1] for s in train], ctx["kernel"])):
                r = posterior(ret(q, g, ctx["ink"]).numpy(), .36)
                p = stroke.stroke_posterior(model, query[day], day, maps)
                blocks.append((q.numpy(), g.numpy(), base, r, p))
        rows = [offer(r, p, ctx["utility"]) for r, p in nested_posteriors(blocks, SEED + 100*fold + hold)]
        record = {k: np.concatenate([r[k] for r in rows]) for k in ("features", "target", "eligible")}
        assert len(record["target"]) == 7224
        tmp = cache.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **record)
        tmp.replace(cache)
        all_rotations.append(record)
    return all_rotations


def fit_gate(rotations):
    def model(data):
        x = np.concatenate([r["features"] for r in data])
        y = np.concatenate([r["target"] for r in data])
        cap = float(np.median(x[:, 0]))
        uncertain = (x[:, 0] <= cap) & np.concatenate([r["eligible"] for r in data])
        gate = make_pipeline(StandardScaler(), Ridge(alpha=150))
        return gate.fit(x[uncertain], y[uncertain]), cap

    cv_score, cv_value = [], []
    for hold, row in enumerate(rotations):
        gate, cap = model([r for i, r in enumerate(rotations) if i != hold])
        x = row["features"]
        uncertain = (x[:, 0] <= cap) & row["eligible"]
        cv_score.append(gate.predict(x[uncertain]))
        cv_value.append(row["target"][uncertain])
    score, value = np.concatenate(cv_score), np.concatenate(cv_value)
    # Choose a gain threshold on inner estimated OCF. Include abstaining.
    thresholds = (float("inf"), 3., 2., 1., .5, 0.)
    table = {}
    for t in thresholds:
        take = score >= t
        table[str(t)] = dict(rows=int(take.sum()), mean_utility_delta=float(np.mean(np.where(take, value, 0))))
    chosen = max(thresholds, key=lambda t: table[str(t)]["mean_utility_delta"])
    budget = float(np.quantile(score, .98))
    final, cap = model(rotations)
    return final, cap, chosen, budget, table


def outer(ctx, mouse, train, raw, maps, gate, cap, threshold, budget, memo):
    f, ids = ctx["f"], ctx["ids"]
    _, queries = stroke.spike_inputs(train, raw)
    model = load_stroke(stroke.OUT / f"model_f{f}_{mouse}.pt", queries[0].shape[1])
    with np.load(stroke.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        frozen = z["revised"]
    with np.load(stroke.EXP70 / f"f{f}_{mouse}.npz") as z:
        baseline = {k: z[k] for k in ("truth", "pred", "score", "new")}
    records = []
    for day, (p, x) in enumerate(zip(frozen, queries)):
        state = offer(p, stroke.stroke_posterior(model, x, day, maps), ctx["utility"])
        features = state["features"]
        margin = gate.predict(features)
        uncertain = features[:, 0] <= cap
        state["uncertain"] = uncertain
        for name, cutoff in (("learned", threshold), ("budget_probe", budget)):
            accept = uncertain & state["eligible"] & (margin >= cutoff)
            hit = (state["old_hit"] & (state["dropped"] != np.arange(N))) | (state["proposal"] == np.arange(N))
            state[f"{name}_accept"] = accept
            state[f"{name}_hit"] = np.where(accept, hit, state["old_hit"])
            state[f"{name}_pred"] = ids[np.where(accept, state["proposal"], state["baseline"])]
        records.append(state)
    combined = {k: np.concatenate([r[k] for r in records]) for k in records[0] if k not in ("features", "target")}
    np.testing.assert_array_equal(ids[combined["baseline"]], baseline["pred"])
    np.testing.assert_array_equal(combined["old_hit"], baseline["new"])
    scores = eval_ocf_closed_bank(baseline["pred"], baseline["truth"], ctx["pix"], memo, n_workers=4)
    np.testing.assert_allclose(scores, baseline["score"], atol=1e-4, rtol=0)
    combined["old_score"] = scores
    combined["truth"] = baseline["truth"]
    for name in ARMS:
        combined[f"{name}_score"] = eval_ocf_closed_bank(combined[f"{name}_pred"], baseline["truth"], ctx["pix"], memo, n_workers=4)
        assert combined[f"{name}_score"].shape == (7224,)
    return combined


def summarize(records, seed):
    def merge(k):
        return np.concatenate([r[k] for r in records])
    baseline = merge("old_hit")
    stroke_hit = merge("stroke_hit")
    return dict(
        rows=len(baseline), uncertain_rows=int(merge("uncertain").sum()), exp70_misses=int((~baseline).sum()),
        stroke_recovers=int((~baseline & stroke_hit).sum()),
        arms={
            arm: dict(
                promoted=int(merge(f"{arm}_accept").sum()),
                gained_hits=int((~baseline & merge(f"{arm}_hit")).sum()),
                lost_hits=int((baseline & ~merge(f"{arm}_hit")).sum()),
                recall100_pct=stroke.stats(100*merge(f"{arm}_hit"), 100*baseline, N, seed),
                exact_ocf=stroke.stats(merge(f"{arm}_score"), merge("old_score"), N, seed),
            ) for arm in ARMS
        },
    )


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    stroke.demo_smoke()
    OUT.mkdir(exist_ok=True, parents=True)
    report = dict(
        ALLOW_KAGGLE_SUBMIT=False, folds={}, seed=SEED,
        protocol="Use only repeats 1–3 to fit the gate. Inner exp70 uses the held-repeat retrievers and its original nine-feature ranker cross-fitted by query glyph within each held repeat. One proposal per query, in the uniform stroke-map top 100 and outside exp70 top 100, ranked by stroke probability times exp70 probability to the .25 power. Ridge predicts paired glyph-pair utility change. Uncertainty cap is the training median of exp70's max posterior. Select promotion cutoff on rotating inner estimated OCF, with abstention eligible. The budget probe uses the upper 2% inner uncertainty-eligible margin quantile and is diagnostic. Held-out repeat 4 uses frozen shipped exp70 and the uniform stroke model. Accepted candidates replace the final exp70 glyph and enter rank 1, displacing its 100th glyph. Exact OCF uses the official PNG metric.",
    )
    for f in (0, 1):
        ctx = stroke.fold_context(f)
        maps = stroke.components(ctx["pix"][ctx["ids"]]).astype(np.float32)
        local = OUT / f"pairs_f{f}.npz"
        memo = ExactPairOCFMemo(local if local.exists() else stroke.OUT / f"pairs_f{f}.npz")
        memo.path = local
        rows = []
        report["folds"][str(f)] = fold = {}
        for mouse in stroke.MICE:
            folder = OUT / f"f{f}_{mouse}"
            folder.mkdir(exist_ok=True)
            raw, train = stroke.mouse_raw(ctx, mouse)
            rotations = inner_data(ctx, mouse, train, maps, folder)
            gate, cap, threshold, budget, table = fit_gate(rotations)
            fold[mouse] = dict(uncertain_max_p=cap, threshold=str(threshold), budget_probe_cutoff=budget, inner=table)
            stroke.save_json(OUT/"REPORT.json", report)
            saved = folder/"outer.npz"
            if saved.exists():
                with np.load(saved) as z:
                    result = dict(z)
            else:
                result = outer(ctx, mouse, train, raw, maps, gate, cap, threshold, budget, memo)
                partial = saved.with_suffix(".partial.npz")
                np.savez_compressed(partial, **result)
                partial.replace(saved)
            rows.append(result)
            fold[mouse]["heldout"] = summarize([result], SEED+f)
            print(f"f{f} {mouse} threshold {threshold}", fold[mouse]["heldout"], flush=True)
            stroke.save_json(OUT/"REPORT.json", report)
        fold["pooled"] = summarize(rows, SEED+f)
        stroke.save_json(OUT/"REPORT.json", report)
    report["promotion_gate_pass"] = all(
        f["pooled"]["arms"]["learned"]["exact_ocf"]["delta_mean"] >= .30
        and f["pooled"]["arms"]["learned"]["exact_ocf"]["z"] >= 2.5
        for f in report["folds"].values()
    )
    stroke.save_json(OUT/"REPORT.json", report)


if __name__ == "__main__":
    main()
