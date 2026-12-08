"""EXP178: Task-3 same-session template shrinkage (raw-mean vs KRR-predicted mix).

In the shipped T3 view term (exp35 `view`, session branch) BOTH same-session templates
are fully replaced by their kernel-ridge (KRR) predictions from the glyph images:
  Gaussian template  = .5 * (KRR(own standardised mean) + KRR(pooled mean))
  Poisson rates      = .5 * (KRR(own mean) + KRR(pooled gain-normalised mean) * gain)
The raw same-session per-glyph mean never enters. EXP175 showed same-session repeats
are the most valuable T3 evidence, so the glyph-specific part that the KRR smoother
cannot predict from pixels may be under-used.

James-Stein style mix: template = (1 - b) * shipped + b * raw same-session mean, with
b = R / (R + kappa) (R = template repeats: 2 inner, 3 outer, 4 on the test), applied to
both the Gaussian template and the Poisson rates. kappa = inf is the shipped view
(asserted: exp70 control reproduced exactly).

Protocol (locked): inner hold-one-training-repeat (R = 2) selects kappa from
{inf, 12, 6, 3} on pooled base-only MBR exact OCF; outer read once (R = 3) through the
shipped ranker + Retriever; every kappa is also scored for the record.
Usage: python -m scripts.run_exp178_t3_raw_template_mix --folds 0 1
"""
import argparse
import json
import pickle
import time

import numpy as np
import torch
from scipy.linalg import solve

import scripts.exp69_contrastive_retrieval as e69
import scripts.exp70_union_reranker as e70
import scripts.exp35_residual_metric as e35
from scripts.exp32_gaussian import GaussianEncoder, signed_templates, add_evidence
from scripts.run_exp29_gain39_timing import gain_ll
from siclink.exp28_krr_assign.features import krr, reliability
from scripts.run_exp166_t3_hungarian import (
    RUNS, EXP70, N_SEEN, fold_context, mouse_raw, shipped_seed, posterior, decode_mbr,
    stats, open_memo, eval_ocf_closed_bank,
)

OUT = RUNS / 'exp178_t3_raw_template_mix'
KAPPAS = (np.inf, 12., 6., 3.)
SHIPPED_VIEW = e69.view
assert SHIPPED_VIEW is e35.view


def make_view(kappa):
    if not np.isfinite(kappa):
        return SHIPPED_VIEW

    def view(fit, query, kernel, session, baseline=True):
        assert session is not None and baseline
        R = fit[0].shape[1]
        b = R / (R + kappa)
        g = GaussianEncoder(fit, kernel)
        means = [x.mean(1) for x in fit]
        gain = [np.maximum(m.mean(0), .001) for m in means]
        pool = krr(np.mean([m / gg for m, gg in zip(means, gain)], 0), kernel)[0]
        rates = .5 * (krr(means[session], kernel)[0] + pool * gain[session])
        rates = (1 - b) * rates + b * np.maximum(means[session], .01)
        w = reliability(means[session], fit[session][:, 0], kernel, power=.5)
        # Gaussian term: GaussianEncoder.likelihood(session branch, seen) with the mixed template
        raw = 2 * np.sqrt(query + .375)
        q = (raw.mean(1) - g.gains[session]) / g.scales[session]
        own_mean = g.standard[session].mean(1)
        own = signed_templates(own_mean, kernel)
        template = .5 * (own[0] + g.kt)
        template = (1 - b) * template + b * own_mean
        cov = .5 * (g.covs[session] + np.mean(g.covs, 0))
        cov = .6 * cov + .4 * np.diag(np.maximum(np.diag(cov), .1)) + .03 * np.eye(len(cov))
        transform = solve(cov, (template * np.sqrt(w)).T, assume_a='pos')
        gauss = (q * np.sqrt(w)) @ transform
        logits = add_evidence(gain_ll(query[:, 0], rates, w), gauss)
        return None, None, logits
    return view


def bases(train, queries, kernel, kappa):
    e69.view = make_view(kappa)
    try:
        return [b for _, _, b in e69.episodes(train, queries, kernel)]
    finally:
        e69.view = SHIPPED_VIEW


def self_check(ctx, raw):
    """The re-implemented view at b ~ 0 must equal the shipped view's logits."""
    from scripts.exp69_contrastive_retrieval import time_bank
    train = [x[:, :3] for x in raw]
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
    fit = [time_bank(x, p)[0] for x, p in zip(train, profiles)]
    q = time_bank(raw[0][:, 3:4], profiles[0])[0]
    a = SHIPPED_VIEW(fit, q, ctx['kernel'], 0)[2]
    b = make_view(1e15)(fit, q, ctx['kernel'], 0)[2]
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
    print('self-check: re-implemented view == shipped view', flush=True)


def inner_select(ctx, memo, raws):
    ids = ctx['ids']
    preds = {k: [] for k in KAPPAS}
    nb = 0
    for mouse, raw in raws.items():
        train = [x[:, :3] for x in raw]
        for hold in range(3):
            src = [np.delete(x, hold, axis=1) for x in train]
            qs = [x[:, hold:hold + 1] for x in train]
            for k in KAPPAS:
                preds[k] += [decode_mbr(b, ctx['utility']) for b in bases(src, qs, ctx['kernel'], k)]
            nb += 3
            print(f'inner {mouse} hold {hold} done', flush=True)
    truth = np.tile(ids, nb)
    table = {}
    for k, p in preds.items():
        s = eval_ocf_closed_bank(ids[np.concatenate(p)], truth, ctx['pix'], memo, n_workers=4)
        table[f'kappa{k:g}'] = float(s.mean())
        print('inner', k, round(table[f'kappa{k:g}'], 4), flush=True)
    return max(table, key=table.get), table


def run_fold(f):
    ctx = fold_context(f)
    ids, n = ctx['ids'], ctx['n']
    memo = open_memo(f)
    memo.path = OUT / f'pairs_f{f}.npz'
    raws = {m: mouse_raw(ctx, m)[0] for m in ('mice1', 'mice2')}
    self_check(ctx, raws['mice2'])
    t0 = time.time()
    selected, table = inner_select(ctx, memo, raws)
    print(f'f{f} inner selected {selected} ({time.time()-t0:.0f}s)', flush=True)
    per_mouse = {}
    for mouse, raw in raws.items():
        train = [x[:, :3] for x in raw]
        qs = [x[:, 3:4] for x in raw]
        seed = shipped_seed(f, mouse)
        model = pickle.load(open(RUNS / 'exp166_t3_hungarian' / 'cache' / f'ranker_f{f}_{mouse}.pkl', 'rb'))
        blob = torch.load(RUNS / 'exp167_t3_seed_ensemble' / 'cache' / f'net_f{f}_{mouse}_s{seed}.pt')
        net = e69.Retriever(blob['width'])
        net.load_state_dict(blob['state'])
        net.eval()
        eps = list(e69.episodes(train, qs, ctx['kernel']))
        others = []
        for q, g, _ in eps:
            with torch.no_grad():
                others.append(posterior(net(q, g, ctx['ink']).numpy(), .36))
        scores = {}
        with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:
            p70, s70 = z['pred'], z['score'].astype('f4')
        scores['ctrl'] = s70
        for k in KAPPAS:
            key = f'kappa{k:g}'
            bs = bases(train, qs, ctx['kernel'], k)
            p = np.concatenate([decode_mbr(e70.rescore(model, b, o, q.numpy(), g.numpy())[0], ctx['utility'])
                                for (q, g, _), o, b in zip(eps, others, bs)])
            if not np.isfinite(k):
                np.testing.assert_array_equal(ids[p], p70)
                continue
            scores[key] = eval_ocf_closed_bank(ids[p], np.tile(ids, 3), ctx['pix'], memo, n_workers=4)
            assert len(scores[key]) == 3 * N_SEEN
            print(f'f{f} {mouse} {key}: {scores[key].mean():.3f} vs exp70 {s70.mean():.3f}; '
                  f'{(ids[p] != p70).mean()*100:.1f}% rows changed', flush=True)
        np.savez_compressed(OUT / f'f{f}_{mouse}.npz', **{f'score_{k}': v for k, v in scores.items()})
        per_mouse[mouse] = scores
    outer = {}
    for key in [k for k in per_mouse['mice1'] if k != 'ctrl']:
        sub = {m: stats(sc[key], sc['ctrl'], n, seed=178 + f) for m, sc in per_mouse.items()}
        both = lambda k: np.concatenate([per_mouse[m][k] for m in ('mice1', 'mice2')])
        sub['both'] = stats(both(key), both('ctrl'), n, seed=178 + f)
        outer[key] = sub
    report = dict(selected=selected, inner=table, outer=outer)
    (OUT / f'f{f}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(selected=selected, inner=table,
                          outer={k: v['both'] for k, v in outer.items()}), indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    for f in args.folds:
        run_fold(f)


if __name__ == '__main__':
    main()
