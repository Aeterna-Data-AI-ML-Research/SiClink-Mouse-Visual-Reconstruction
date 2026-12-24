"""Predict a glyph's coarse stroke maps from spikes and retrieve over the full Task 3 bank."""
import json

import numpy as np
import torch
from scipy.special import softmax
from torch import nn
from torch.nn import functional as F

from scripts.exp66_visual_retrieval import neural_features
from scripts.run_exp166_t3_hungarian import CACHE as BASE_CACHE, EXP70, RUNS, fold_context, mouse_raw, stats
from scripts.run_exp188_t3_stroke_ll import components
from siclink.exp28_krr_assign.baseline import load_block
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

OUT = RUNS / "t3_stroke_map"
EPOCHS = 8
BATCH = 256
FUSION_WEIGHT = .10
STROKE_LOGIT_SCALE = 1.5
MICE = ("mice1", "mice2")


class StrokeMap(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(.15), nn.Linear(width + 3, 640), nn.LayerNorm(640),
            nn.GELU(), nn.Dropout(.25), nn.Linear(640, 320),
        )

    def forward(self, x, day):
        return self.net(torch.cat((x, F.one_hot(day, num_classes=3).float()), dim=1))


def save_json(path, values):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def fit(normalized, maps, seed, epochs, checkpoint=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(maps)
    design = torch.from_numpy(np.concatenate([x.reshape(-1, x.shape[-1]) for x in normalized]))
    glyph = torch.from_numpy(np.concatenate([np.repeat(np.arange(n), x.shape[1]) for x in normalized]))
    day = torch.from_numpy(np.concatenate([np.full(n * x.shape[1], j) for j, x in enumerate(normalized)]))
    targets = torch.from_numpy(maps)
    net = StrokeMap(design.shape[1])
    assert sum(p.numel() for p in net.parameters()) >= 300_000
    opt = torch.optim.AdamW(net.parameters(), lr=.0007, weight_decay=.02)
    losses = []
    start = 0
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state = json.loads(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        losses = state["losses"]
        start = len(losses)
    for epoch in range(start, epochs):
        running = 0.0
        order = rng.permutation(len(design))
        for batch in np.array_split(order, int(np.ceil(len(order) / BATCH))):
            pred = net(design[batch], day[batch])
            truth = targets[glyph[batch]]
            # The regression learns the spatial map. The angular term matches retrieval.
            loss = F.smooth_l1_loss(pred, truth) + .25 * (1 - F.cosine_similarity(pred, truth).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += float(loss.detach()) * len(batch)
        losses.append(running / len(design))
        if checkpoint is not None:
            partial = checkpoint.with_suffix(".partial")
            torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), losses=losses,
                            numpy_rng=json.dumps(rng.bit_generator.state), torch_rng=torch.get_rng_state()), partial)
            partial.replace(checkpoint)
            print(checkpoint.stem, "epoch", epoch + 1, "loss", round(losses[-1], 6), flush=True)
    assert len(losses) == epochs and np.isfinite(losses).all()
    return net.eval(), losses


def spike_inputs(train, raw):
    inputs, query = [], []
    for x, y in zip(train, raw):
        features = neural_features(x)
        mu = features.mean((0, 1))
        sigma = np.maximum(.12, features.std((0, 1)))
        inputs.append(((features - mu) / sigma).astype(np.float32))
        query.append(((neural_features(y[:, 3:4])[:, 0] - mu) / sigma).astype(np.float32))
    return inputs, query


def stroke_posterior(net, inputs, day, maps):
    with torch.no_grad():
        x = torch.from_numpy(inputs)
        estimates = net(x, torch.full((len(x),), day))
        assert estimates.shape == maps.shape
        predicted = F.normalize(estimates)
        gallery = F.normalize(torch.from_numpy(maps))
        scores = (predicted @ gallery.T).numpy()
    centered = scores - scores.mean(1, keepdims=True)
    return softmax(STROKE_LOGIT_SCALE * centered / np.maximum(centered.std(1, keepdims=True), .01), axis=1)


def hit100(p):
    return (np.argpartition(p, -100, axis=1)[:, -100:] == np.arange(len(p))[:, None]).any(1)


def demo_smoke():
    root = load_paths().demo
    pixels = np.load(root / "train" / "pictures.npz")["images"][:4]
    block = load_block(root / "train/mice1/session1.npz", 134, [(i, i+1) for i in range(25)])
    x = block["X"].reshape(4, 1, 134, 25)
    raw = [np.repeat(x, 4, axis=1)] * 3
    train, query = spike_inputs([x[:, :3] for x in raw], raw)
    maps = components(pixels).astype(np.float32)
    net, _ = fit(train, maps, 199, 1)
    posterior = stroke_posterior(net, query[0], 0, maps)
    np.testing.assert_allclose(posterior.sum(1), 1, atol=1e-6)


def evaluate(ctx, mouse, maps, memo):
    f, ids = ctx["f"], ctx["ids"]
    cache = OUT / f"f{f}_{mouse}.npz"
    if cache.exists():
        with np.load(cache) as data:
            return dict(data)
    raw, train = mouse_raw(ctx, mouse)
    inputs, queries = spike_inputs(train, raw)
    assert len(inputs) == len(queries) == 3 and all(x.shape[:2] == (2408, 3) for x in inputs)
    seed = 19900 + 2*f + int(mouse[-1])
    net, losses = fit(inputs, maps, seed, EPOCHS, OUT / f"model_f{f}_{mouse}.pt")
    assert losses[-1] < losses[0]
    with np.load(BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        shipped = z["revised"]
    with np.load(EXP70 / f"f{f}_{mouse}.npz") as z:
        reference = {k: z[k] for k in ("pred", "score", "truth", "new")}
    assert shipped.shape == (3, 2408, 2408)
    np.testing.assert_array_equal(reference["truth"], np.tile(ids, 3))
    metrics = {k: [] for k in ("old_hit","stroke_hit","fused_hit","old_pred","fused_pred")}
    for j, (x, p) in enumerate(zip(queries, shipped)):
        stroke = stroke_posterior(net, x, j, maps)
        fused = (1-FUSION_WEIGHT)*p + FUSION_WEIGHT*stroke
        for key, posterior in (("old", p), ("stroke", stroke), ("fused", fused)):
            metrics[key+"_hit"].append(hit100(posterior))
        metrics["old_pred"].append(ids[(p @ ctx["utility"].T).argmax(1)])
        metrics["fused_pred"].append(ids[(fused @ ctx["utility"].T).argmax(1)])
    record = {k: np.concatenate(v) for k,v in metrics.items()}
    np.testing.assert_array_equal(record["old_pred"], reference["pred"])
    np.testing.assert_array_equal(record["old_hit"], reference["new"])
    for label in ("old","fused"):
        score = eval_ocf_closed_bank(record[label+"_pred"], reference["truth"], ctx["pix"], memo, n_workers=4)
        assert score.shape == (7224,)
        record[label+"_score"] = score
    np.testing.assert_allclose(record["old_score"], reference["score"], atol=1e-4, rtol=0)
    record["losses"] = np.array(losses)
    partial = cache.with_suffix(".partial.npz")
    np.savez_compressed(partial, **record)
    partial.replace(cache)
    return record


def summarize(records, seed):
    def read(key):
        return np.concatenate([r[key] for r in records])
    shipped, stroke, fused = (read(k+"_hit") for k in ("old", "stroke", "fused"))
    missed = ~shipped
    recovered = int((missed & stroke).sum())
    promoted = int((missed & fused).sum())
    lost = int((shipped & ~fused).sum())
    return dict(
        queries=len(missed), outside_exp70_top100=int(missed.sum()),
        stroke_recovered=recovered, stroke_recovered_pct=100*recovered/int(missed.sum()),
        stroke_recall_pct=100*float(stroke.mean()), optimistic_union_recall_pct=100*float((shipped | stroke).mean()),
        fused_new_hits=promoted, fused_lost_hits=lost,
        recall_pct=stats(100*fused, 100*shipped, 2408, seed),
        exact_ocf=stats(read("fused_score"), read("old_score"), 2408, seed),
    )


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    demo_smoke()
    OUT.mkdir(exist_ok=True, parents=True)
    report = dict(
        ALLOW_KAGGLE_SUBMIT=False, epochs=EPOCHS, fusion_weight=FUSION_WEIGHT,
        stroke_logit_scale=STROKE_LOGIT_SCALE, folds={},
        protocol="One direct spike-to-map MLP per mouse per fold, three labeled sessions and repeats 1–3. Four exp69 spike windows, training-only per-session scaling, and learned conditioning on session. Regress training glyph's 8×8 ink and four oriented contour maps (EXP188 image descriptor). Retrieve across all 2,408 gallery glyphs by cosine. Fixed 10% arithmetic fusion with frozen exp70 probabilities before shipped expected-OCF decoding. Repeat 4 completely held out. Two full folds.",
    )
    path = OUT / "REPORT.json"
    for f in (0,1):
        ctx = fold_context(f)
        maps = components(ctx["pix"][ctx["ids"]]).astype(np.float32)
        local = OUT / f"pairs_f{f}.npz"
        memo = ExactPairOCFMemo(local if local.exists() else BASE_CACHE.parent / f"pairs_f{f}.npz")
        memo.path = local
        rows = []
        report["folds"][str(f)] = fold_report = {}
        for mouse in MICE:
            row = evaluate(ctx, mouse, maps, memo)
            rows.append(row)
            fold_report[mouse] = summarize([row], 199+f) | {"losses": row["losses"].tolist()}
            print(f"finished f{f} {mouse}", fold_report[mouse], flush=True)
            save_json(path, report)
        fold_report["pooled"] = summarize(rows, 199+f)
        save_json(path, report)
    report["promotion_gate_pass"] = all(
        f["pooled"]["exact_ocf"]["delta_mean"] >= .30 and f["pooled"]["exact_ocf"]["z"] >= 2.5
        for f in report["folds"].values()
    )
    save_json(path, report)


if __name__ == "__main__":
    main()
