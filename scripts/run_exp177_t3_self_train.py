"""EXP177: Task-3 transductive self-training of the same-session templates (TRANSDUCTIVE).

Motivation: EXP175 showed T3 base OCF climbs +0.6..+1.0 when the same-session template
gets one more repeat (k2 -> k3). Each T3 query block (one mouse-session) holds every glyph
exactly once, i.e. it is an unlabelled extra repeat of the whole bank. EXP168 turned a
similar idea into a T2 pass. Here the confident query rows are pseudo-labelled and their
trials are appended to that session's training repeats as an extra repeat, then the base
evidence (view + time) is recomputed; the shipped ranker and Retriever are unchanged.

Augmented session array (n, R+1, U, T): slot R holds the query trial of the row that
pseudo-labels glyph g (top-rho most confident rows of the block, one row per glyph, the
more confident row wins); glyphs without a pseudo trial get a copy of one of their own
repeats (g mod R), which leaves their template mean unchanged. Arm 'dup' (rho = 0:
copies only) isolates the copy effect.

Protocol (locked):
  inner: per mouse, hold each training repeat r as the query with templates from the other
         two; pseudo-labels from the inner base posterior; decode base' with shipped MBR;
         grid rho in {0 (dup), .1, .2, .4} plus 'plain' (no augmentation); select one
         setting on pooled inner exact OCF.
  outer: query repeat 3, three training repeats; pseudo-labels from the shipped exp70
         revised posterior; base' -> shipped rescore (cached ranker + Retriever) -> MBR.
         Control asserted == exp70. All rho are scored; only the inner-selected one gates.
Usage: python -m scripts.run_exp177_t3_self_train --folds 0 1
"""
import argparse
import json
import pickle
import time

import numpy as np
import torch

import scripts.exp69_contrastive_retrieval as e69
import scripts.exp70_union_reranker as e70
from scripts.run_exp166_t3_hungarian import (
    RUNS, EXP70, N_SEEN, fold_context, mouse_raw, shipped_seed, posterior, decode_mbr,
    stats, open_memo, eval_ocf_closed_bank,
)

OUT = RUNS / 'exp177_t3_self_train'
RHOS = (0., .1, .2, .4)


def pseudo_labels(p, rho):
    """p (n,n) posterior of one block -> {glyph: row} for the top-rho confident rows."""
    if rho <= 0:
        return {}
    conf = p.max(1)
    lab = p.argmax(1)
    order = np.argsort(-conf)[:int(round(rho * len(p)))]
    out = {}
    for i in order:  # most confident first wins a glyph
        out.setdefault(int(lab[i]), int(i))
    return out


def augment(train, queries, labels):
    """train list of (n,R,U,T); queries list of (n,1,U,T); labels list of {glyph: row}."""
    out = []
    for x, q, lab in zip(train, queries, labels):
        n, R = x.shape[:2]
        extra = x[np.arange(n), np.arange(n) % R].copy()
        for g, i in lab.items():
            extra[g] = q[i, 0]
        out.append(np.concatenate([x, extra[:, None]], axis=1))
    return out


def bases(train, queries, kernel):
    return [b for _, _, b in e69.episodes(train, queries, kernel)]


def inner_select(ctx, memo, raws):
    ids = ctx['ids']
    keys = ['plain'] + [f'rho{r:g}' for r in RHOS]
    preds = {k: [] for k in keys}
    nrows = 0
    for mouse, raw in raws.items():
        train = [x[:, :3] for x in raw]
        for hold in range(3):
            src = [np.delete(x, hold, axis=1) for x in train]
            qs = [x[:, hold:hold + 1] for x in train]
            b0 = bases(src, qs, ctx['kernel'])
            preds['plain'] += [decode_mbr(b, ctx['utility']) for b in b0]
            for r in RHOS:
                labs = [pseudo_labels(b, r) for b in b0]
                b1 = bases(augment(src, qs, labs), qs, ctx['kernel'])
                preds[f'rho{r:g}'] += [decode_mbr(b, ctx['utility']) for b in b1]
            nrows += 3
            print(f'inner {mouse} hold {hold} done', flush=True)
    truth = np.tile(ids, nrows)
    table = {}
    for k, p in preds.items():
        s = eval_ocf_closed_bank(ids[np.concatenate(p)], truth, ctx['pix'], memo, n_workers=4)
        table[k] = float(s.mean())
        print('inner', k, round(table[k], 4), flush=True)
    return max(table, key=table.get), table


def run_fold(f):
    ctx = fold_context(f)
    ids, n = ctx['ids'], ctx['n']
    memo = open_memo(f)
    memo.path = OUT / f'pairs_f{f}.npz'
    raws = {m: mouse_raw(ctx, m)[0] for m in ('mice1', 'mice2')}
    t0 = time.time()
    selected, table = inner_select(ctx, memo, raws)
    print(f'f{f} inner selected {selected} ({time.time()-t0:.0f}s)', flush=True)
    per_mouse, acc = {}, {}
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
        others, revised0 = [], []
        for q, g, base in eps:
            with torch.no_grad():
                o = posterior(net(q, g, ctx['ink']).numpy(), .36)
            others.append(o)
            revised0.append(e70.rescore(model, base, o, q.numpy(), g.numpy())[0])
        p_ctrl = np.concatenate([decode_mbr(r, ctx['utility']) for r in revised0])
        with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(ids[p_ctrl], z['pred'])
            scores = {'ctrl': z['score'].astype('f4')}
        acc[mouse] = {}
        preds = {}
        for r in RHOS:
            key = f'rho{r:g}'
            labs = [pseudo_labels(rv, r) for rv in revised0]
            acc[mouse][key] = float(np.mean([np.mean([g == i for g, i in lab.items()]) if lab else np.nan
                                             for lab in labs])) if r > 0 else None
            b1 = bases(augment(train, qs, labs), qs, ctx['kernel'])
            out = []
            for (q, g, _), o, b in zip(eps, others, b1):
                out.append(decode_mbr(e70.rescore(model, b, o, q.numpy(), g.numpy())[0], ctx['utility']))
            preds[key] = np.concatenate(out)
            scores[key] = eval_ocf_closed_bank(ids[preds[key]], np.tile(ids, 3), ctx['pix'], memo,
                                               n_workers=4)
            assert len(scores[key]) == 3 * N_SEEN
            print(f'f{f} {mouse} {key}: {scores[key].mean():.3f} vs exp70 {scores["ctrl"].mean():.3f}; '
                  f'pseudo acc {acc[mouse][key]}; {(preds[key] != p_ctrl).mean()*100:.1f}% rows changed',
                  flush=True)
        np.savez_compressed(OUT / f'f{f}_{mouse}.npz', **{f'pred_{k}': ids[v] for k, v in preds.items()},
                            **{f'score_{k}': v for k, v in scores.items()})
        per_mouse[mouse] = scores
    outer = {}
    for key in [f'rho{r:g}' for r in RHOS]:
        sub = {m: stats(sc[key], sc['ctrl'], n, seed=177 + f) for m, sc in per_mouse.items()}
        both = lambda k: np.concatenate([per_mouse[m][k] for m in ('mice1', 'mice2')])
        sub['both'] = stats(both(key), both('ctrl'), n, seed=177 + f)
        outer[key] = sub
    report = dict(selected=selected, inner=table, outer=outer, pseudo_acc=acc)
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
