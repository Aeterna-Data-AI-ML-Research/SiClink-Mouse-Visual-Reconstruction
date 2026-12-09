"""EXP179: Task-3 cross-mouse pretraining of the exp69 Retriever trunk.

EXP174 found that a bigger Retriever overfits the 3 training repeats of one mouse. This
tests the other way to get more data: pretrain the shared parts of the shipped Retriever
(hidden->embedding layers and the visual ink branch) on the OTHER mouse's training repeats
(same glyph bank, different neurons, so mouse-specific input layers), then fine-tune on
the target mouse with the unchanged exp69 schedule. Everything else in exp70 (ranker built
from inner nets, rescore, MBR) is retrained with the same patched fit_bank, so ranker
features stay consistent with the outer net.

Pretraining bank (other mouse, training sessions, repeats 0-2 only; repeat 3 is never
used): for each held repeat h, query = repeat h, gallery = mean of the other two repeats
(.5 same-session + .5 shared, per-session standardised, as exp70.inner_net), hard
negatives = top-12 cosine. Pretrain: 4 epochs, same loss as exp69, fresh input layer.
Fine-tune: new input layer for the target mouse, trunk + visual initialised from
pretraining, exp69's 6 epochs / LR / weight decay unchanged.

One fixed configuration, no selection; read once per fold against exp70.
Usage: python -m scripts.run_exp179_t3_crossmouse_pretrain --folds 0 1
"""
import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

import scripts.exp69_contrastive_retrieval as e69
import scripts.exp70_union_reranker as e70
from scripts.exp66_visual_retrieval import neural_features
from scripts.exp63_task3_retrieval import top
from scripts.run_exp166_t3_hungarian import (
    RUNS, EXP70, N_SEEN, fold_context, mouse_raw, shipped_seed, posterior, decode_mbr,
    stats, open_memo, eval_ocf_closed_bank,
)

OUT = RUNS / 'exp179_t3_crossmouse_pretrain'
PRE_EPOCHS = 4
ORIG_FIT_BANK = e69.fit_bank
STATE = {}


def pretrain_bank(train):
    z = [neural_features(x) for x in train]
    bank = []
    for hold in range(train[0].shape[1]):
        gallery = [np.delete(x, hold, axis=1).mean(1) for x in z]
        means = [g.mean(0) for g in gallery]
        scales = [np.maximum(g.std(0), .12) for g in gallery]
        gallery = [(g - m) / s for g, m, s in zip(gallery, means, scales)]
        shared = np.mean(gallery, axis=0)
        for j, x in enumerate(z):
            q = (x[:, hold] - means[j]) / scales[j]
            g = .5 * gallery[j] + .5 * shared
            sim = e70.normalized(q) @ e70.normalized(g).T
            missed = ~(top(sim, 200) == np.arange(len(q))[:, None]).any(1)
            bank.append((torch.from_numpy(q.astype('f')), torch.from_numpy(g.astype('f')), missed, top(sim, 12)))
    return bank


def train_epochs(net, bank, ink, rng, epochs):
    opt = torch.optim.AdamW(net.parameters(), lr=.00045, weight_decay=.02)
    losses = []
    for _ in range(epochs):
        total = count = 0
        for e in rng.permutation(len(bank)):
            q, g, missed, hard = bank[e]
            for batch in np.array_split(rng.permutation(len(q)), 10):
                distractors = hard[batch, rng.integers(12, size=len(batch))]
                gallery = np.unique(np.concatenate([batch, distractors]))
                truth = torch.from_numpy(np.searchsorted(gallery, batch))
                logits = net(q[batch], g[gallery], ink[gallery])
                weight = torch.from_numpy((1. + missed[batch]).astype('f'))
                loss = (weight * F.cross_entropy(logits, truth, reduction='none')).sum() / weight.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
                count += len(batch)
        losses.append(total / count)
    return losses


def pretrained_trunk(ink):
    """Pretrain once per (fold, target mouse) on the other mouse; cached in STATE."""
    if 'trunk' not in STATE:
        rng = np.random.default_rng(STATE['seed'] + 5000)
        torch.manual_seed(STATE['seed'] + 5000)
        bank = STATE['other_bank']
        net = e69.Retriever(bank[0][0].shape[1])
        losses = train_epochs(net, bank, ink, rng, PRE_EPOCHS)
        print('pretrain (other mouse) losses', np.round(losses, 4).tolist(), flush=True)
        assert losses[-1] < losses[0]
        STATE['trunk'] = {k: v.clone() for k, v in net.state_dict().items() if not k.startswith('encoder.1.')}
    return STATE['trunk']


def fit_bank_xm(bank, ink, rng):
    """Drop-in for exp69.fit_bank: same schedule, trunk initialised from the other mouse."""
    net = e69.Retriever(bank[0][0].shape[1])
    params = sum(p.numel() for p in net.parameters())
    assert params >= 300000
    trunk = pretrained_trunk(ink)
    missing, unexpected = net.load_state_dict(trunk, strict=False)
    assert set(missing) == {'encoder.1.weight', 'encoder.1.bias'} and not unexpected, (missing, unexpected)
    losses = train_epochs(net, bank, ink, rng, 6)
    print('parameters', params, 'epoch losses', losses, flush=True)
    assert losses[-1] < losses[0]
    return net.eval(), losses


def run_fold(f):
    e69.fit_bank = fit_bank_xm
    e70.fit_bank = fit_bank_xm
    ctx = fold_context(f)
    ids, n = ctx['ids'], ctx['n']
    memo = open_memo(f)
    memo.path = OUT / f'pairs_f{f}.npz'
    raws = {m: mouse_raw(ctx, m)[0] for m in ('mice1', 'mice2')}
    per_mouse = {}
    for mouse, other in (('mice1', 'mice2'), ('mice2', 'mice1')):
        t0 = time.time()
        raw = raws[mouse]
        train = [x[:, :3] for x in raw]
        seed = shipped_seed(f, mouse)
        STATE.clear()
        STATE.update(seed=seed, other_bank=pretrain_bank([x[:, :3] for x in raws[other]]))
        model = e70.ranker(train, ctx['kernel'], ctx['ink'], seed + 1000)
        net, _ = e69.train_model(train, ctx['kernel'], ctx['ink'], seed)
        preds = []
        for q, g, base in e69.episodes(train, [x[:, 3:4] for x in raw], ctx['kernel']):
            with torch.no_grad():
                o = posterior(net(q, g, ctx['ink']).numpy(), .36)
            preds.append(decode_mbr(e70.rescore(model, base, o, q.numpy(), g.numpy())[0], ctx['utility']))
        p = np.concatenate(preds)
        with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:
            p70, s70 = z['pred'], z['score'].astype('f4')
        s = eval_ocf_closed_bank(ids[p], np.tile(ids, 3), ctx['pix'], memo, n_workers=4)
        assert len(s) == 3 * N_SEEN
        per_mouse[mouse] = dict(ctrl=s70, xm=s)
        np.savez_compressed(OUT / f'f{f}_{mouse}.npz', pred=ids[p], score=s)
        print(f'f{f} {mouse}: xm {s.mean():.3f} vs exp70 {s70.mean():.3f}; '
              f'{(ids[p] != p70).mean()*100:.1f}% rows changed; {time.time()-t0:.0f}s', flush=True)
    e69.fit_bank = e70.fit_bank = ORIG_FIT_BANK
    rep = {m: stats(v['xm'], v['ctrl'], n, seed=179 + f) for m, v in per_mouse.items()}
    both = lambda k: np.concatenate([per_mouse[m][k] for m in ('mice1', 'mice2')])
    rep['both'] = stats(both('xm'), both('ctrl'), n, seed=179 + f)
    (OUT / f'f{f}.json').write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=1), flush=True)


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
