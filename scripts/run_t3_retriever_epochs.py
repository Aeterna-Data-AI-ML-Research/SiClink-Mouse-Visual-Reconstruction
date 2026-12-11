"""Select exp69's training duration within repeats, then evaluate inside frozen exp70."""
import json
from functools import partial

import numpy as np
import torch

from scripts.exp69_contrastive_retrieval import Retriever, train_model
from scripts.exp70_union_reranker import inner_net, episodes, posterior, rescore, eval_ocf_closed_bank, ExactPairOCFMemo
from scripts.run_exp166_t3_hungarian import CACHE as BASE_CACHE, EXP70, RUNS, fold_context, get_ranker, mouse_raw, shipped_seed, stats
from siclink.exp28_krr_assign.baseline import load_block
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

OUT = RUNS / "t3_retriever_epochs"
EPOCHS = (6, 10, 14)
MICE = ("mice1", "mice2")


def save_json(path, report):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def checkpoint_train(trainer, path):
    paths = {epoch: path / f"epoch{epoch}.pt" for epoch in EPOCHS}
    if all(p.is_file() for p in paths.values()):
        return paths
    path.mkdir(parents=True, exist_ok=True)
    losses = []

    def callback(epoch, net, loss):
        losses.append(loss)
        if epoch in paths:
            tmp = paths[epoch].with_suffix(".partial")
            torch.save({"state": net.state_dict(), "width": net.encoder[1].in_features, "losses": losses.copy()}, tmp)
            tmp.replace(paths[epoch])
            print(path.relative_to(OUT), "epoch", epoch, "loss", round(loss, 5), flush=True)

    trainer(epochs=max(EPOCHS), on_epoch=callback)
    return paths


def load_net(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = Retriever(state["width"])
    net.load_state_dict(state["state"])
    return net.eval(), state["losses"]


def hit100(scores):
    shortlisted = np.argpartition(scores, -100, axis=1)[:, -100:]
    return (shortlisted == np.arange(len(scores))[:, None]).any(1)


def inner_eval(ctx, mouse, train):
    fold = ctx["f"]
    directory = OUT / f"f{fold}_{mouse}"
    records = {}
    for hold in range(3):
        path = directory / f"inner_repeat{hold+1}"
        summary = path / "recall.json"
        if summary.exists():
            records[str(hold+1)] = json.loads(summary.read_text())
            continue
        source = [np.delete(s, hold, axis=1) for s in train]
        inner_seed = shipped_seed(fold, mouse) + 1000 + hold
        paths = checkpoint_train(partial(inner_net, source, ctx["ink"], inner_seed), path)
        nets = {epoch: load_net(p)[0] for epoch, p in paths.items()}
        hits = {epoch: [] for epoch in EPOCHS}
        queries = [x[:, hold:hold+1] for x in train]
        with torch.no_grad():
            for q, g, _ in episodes(source, queries, ctx["kernel"]):
                for epoch, net in nets.items():
                    hits[epoch].append(hit100(net(q, g, ctx["ink"]).numpy()))
        assert all(np.asarray(blocks).shape == (3, 2408) for blocks in hits.values())
        rec = {str(e): int(np.sum(v)) for e, v in hits.items()}
        save_json(summary, rec)
        print(f"f{fold} {mouse} inner repeat {hold+1} R@100 x/7224", rec, flush=True)
        records[str(hold+1)] = rec
    return records


def outer_eval(ctx, mouse, raw, train, chosen, memo):
    fold = ctx["f"]
    path = OUT / f"f{fold}_{mouse}" / "outer"
    results = path / f"read_epoch{chosen}.npz"
    if results.exists():
        with np.load(results) as data:
            return dict(data)
    train_full = partial(train_model, train, ctx["kernel"], ctx["ink"], shipped_seed(fold, mouse))
    paths = checkpoint_train(train_full, path)
    probe, _ = load_net(paths[chosen])
    six, _ = load_net(paths[6])
    ranker = get_ranker(ctx, mouse, train)
    with np.load(BASE_CACHE / f"revised_f{fold}_{mouse}.npz") as data:
        frozen = data["revised"]
    with np.load(EXP70 / f"f{fold}_{mouse}.npz") as data:
        shipped = {k: data[k] for k in ("pred", "score", "new", "truth")}
    assert frozen.shape == (3, 2408, 2408)
    ids = ctx["ids"]
    np.testing.assert_array_equal(shipped["truth"], np.tile(ids, 3))
    frozen_pred, frozen_hits, refit_six, refit_hits, raw_six_hits, candidate, hits, raw_probe_hits = ([] for _ in range(8))
    with torch.no_grad():
        for j, (q, g, base) in enumerate(episodes(train, [s[:, 3:4] for s in raw], ctx["kernel"])):
            before = posterior(six(q, g, ctx["ink"]).numpy(), .36)
            r6 = rescore(ranker, base, before, q.numpy(), g.numpy())[0]
            refit_six.append(ids[(r6 @ ctx["utility"].T).argmax(1)])
            refit_hits.append(hit100(r6))
            raw_six_hits.append(hit100(before))
            frozen_pred.append(ids[(frozen[j] @ ctx["utility"].T).argmax(1)])
            frozen_hits.append(hit100(frozen[j]))
            if chosen == 6:
                after = before
                revised = r6
            else:
                after = posterior(probe(q, g, ctx["ink"]).numpy(), .36)
                revised = rescore(ranker, base, after, q.numpy(), g.numpy())[0]
            candidate.append(ids[(revised @ ctx["utility"].T).argmax(1)])
            hits.append(hit100(revised))
            raw_probe_hits.append(hit100(after))
    np.testing.assert_array_equal(np.concatenate(frozen_pred), shipped["pred"])
    np.testing.assert_array_equal(np.concatenate(frozen_hits), shipped["new"])
    pred = np.concatenate(candidate)
    pred6 = np.concatenate(refit_six)
    score = eval_ocf_closed_bank(pred, shipped["truth"], ctx["pix"], memo, n_workers=4)
    score6 = score if chosen == 6 else eval_ocf_closed_bank(pred6, shipped["truth"], ctx["pix"], memo, n_workers=4)
    assert score.shape == score6.shape == (7224,)
    result = dict(shipped_score=shipped["score"], score=score, score6=score6,
                  shipped_recall=shipped["new"], recall=np.concatenate(hits), recall6=np.concatenate(refit_hits),
                  raw_recall=np.concatenate(raw_probe_hits), raw_recall6=np.concatenate(raw_six_hits),
                  shipped_pred=shipped["pred"], pred=pred, pred6=pred6)
    partial_path = results.with_suffix(".partial.npz")
    np.savez_compressed(partial_path, **result)
    partial_path.replace(results)
    return result


def summarize(rows, choice, seed):
    def read(key):
        return np.concatenate([row[key] for row in rows])
    def pair(cand, base, scale=1):
        return stats(read(cand) * scale, read(base) * scale, 2408, seed)
    return dict(
        queries=len(read("score")), chosen_epoch=choice,
        exact_ocf_vs_shipped=pair("score", "shipped_score"),
        reranked_recall100_pct_vs_shipped=pair("recall", "shipped_recall", 100),
        raw_recall100_pct_vs_refit_epoch6=pair("raw_recall", "raw_recall6", 100),
        exact_ocf_vs_refit_epoch6=pair("score", "score6"),
        refit_epoch6_exact_ocf_vs_shipped=pair("score6", "shipped_score"),
        refit_epoch6_reranked_recall100_pct_vs_shipped=pair("recall6", "shipped_recall", 100),
        epoch6_prediction_agreement=float((read("pred6") == read("shipped_pred")).mean()),
    )


def demo_smoke():
    root = load_paths().demo
    counts = load_block(root / "train/mice1/session1.npz", 134, windows=[(i, i+1) for i in range(25)])["X"]
    raw = np.resize(counts, (240, 2, 134, 25))
    ink = torch.zeros((240, 256), dtype=torch.float32)
    captured = []
    model = inner_net([raw, raw], ink, 196, epochs=1, on_epoch=lambda epoch, _, loss: captured.append((epoch, loss)))
    assert len(captured) == 1 and np.isfinite(captured[0][1]) and not model.training


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    demo_smoke()
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(
        epochs=EPOCHS, torch_version=str(torch.__version__), numpy_version=np.__version__,
        ALLOW_KAGGLE_SUBMIT=False, folds={},
        protocol="Three inner rotations per mouse and fold (train on two of repeats 1–3). Use exp70's original two-repeat inner_net negative mining. Select a shared epoch per fold by pooled inner standalone top-100 recall; prefer fewer epochs on ties. Checkpoint original exp69 training on all three fitting repeats, then evaluate only the chosen epoch and the six-epoch refit parity control on untouched repeat 4. Exp70 logistic ranker and utility stay frozen. Compare with stored shipped exp70 exact scores and posterior top-100s.",
    )
    for fold in (0, 1):
        ctx = fold_context(fold)
        by_mouse = {m: mouse_raw(ctx, m) for m in MICE}
        inner = {m: inner_eval(ctx, m, train) for m, (_, train) in by_mouse.items()}
        totals = {str(e): sum(inner[m][str(h)][str(e)] for m in MICE for h in (1,2,3)) for e in EPOCHS}
        chosen = max(EPOCHS, key=lambda e: totals[str(e)])
        selection = dict(inner_hits=inner, inner_recall_pct={e: 100*x/(6*7224) for e,x in totals.items()},
                         selected_epoch=chosen)
        report["folds"][str(fold)] = selection
        save_json(OUT / "REPORT.json", report)
        print("locked", fold, chosen, selection["inner_recall_pct"], flush=True)
        local = OUT / f"pairs_f{fold}.npz"
        shared = BASE_CACHE.parent / f"pairs_f{fold}.npz"
        memo = ExactPairOCFMemo(local if local.exists() else shared)
        memo.path = local
        rows = []
        for mouse, (raw, train) in by_mouse.items():
            result = outer_eval(ctx, mouse, raw, train, chosen, memo)
            rows.append(result)
            selection[mouse] = summarize([result], chosen, seed=198 + fold)
            print(f"outer f{fold} {mouse}", selection[mouse], flush=True)
            save_json(OUT / "REPORT.json", report)
        selection["pooled"] = summarize(rows, chosen, seed=198 + fold)
        save_json(OUT / "REPORT.json", report)
    report["promotion_gate_pass"] = all(
        f["pooled"]["exact_ocf_vs_shipped"]["delta_mean"] >= .30
        and f["pooled"]["exact_ocf_vs_shipped"]["z"] >= 2.5
        and f["pooled"]["exact_ocf_vs_refit_epoch6"]["delta_mean"] > 0
        for f in report["folds"].values()
    )
    save_json(OUT / "REPORT.json", report)


if __name__ == "__main__":
    main()
