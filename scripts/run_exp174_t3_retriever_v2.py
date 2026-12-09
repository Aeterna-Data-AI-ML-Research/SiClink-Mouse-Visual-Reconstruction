"""EXP174: stronger Task-3 primary neural identifier (Retriever v2, Mac MPS) inside exp70.

The shipped exp69 Retriever is a 1-hidden-layer MLP (640) on 4-window sqrt counts,
trained 6 epochs on CPU with a 12-hard-negative sampled softmax. EXP167 showed its
seed variance is not the bottleneck; this tests whether a *stronger* model is.

RetrieverV2 (same call signature net(q, g, ink) -> logits, so exp70's ranker,
inner nets, rescore and decode are untouched):
  - query/template encoder: 2 residual 1024-wide GELU blocks, LayerNorm, 256-d output
  - visual branch: 2-layer MLP on the 16x16 ink map (vs one linear layer)
  - per-glyph learned offset embedding (closed-set T3; heavy weight decay),
    used only when the gallery is the full glyph bank
  - learnable logit scale
  - training: full softmax over the whole gallery (all 2408 glyphs) every step,
    missed-row weight 2 (as exp69), input dropout + Gaussian feature noise, 14 epochs,
    AdamW + cosine LR, on MPS; inference on CPU
Arms (each is a full exp70 retrain: 3 inner rankers' nets + outer net):
  V2w4  RetrieverV2 on the shipped 4-window features (capacity only)
  V2w8  RetrieverV2 on 8 finer windows (capacity + timing)
Blend: each arm is also decoded with the Retriever's geometric blend weight raised
from the shipped .15 to .30 and .50 (arm keys <arm>_b0.3 / _b0.5); a blend weight
is selected on fold 0 and read once on fold 1.
Arm V1 = shipped Retriever + shipped ranker at blend .15/.30/.50 (blend-only control).
Control: shipped exp70 preds/scores (EXP70 npz). Standalone retrieval recall of the
new `other` posterior vs the shipped Retriever is logged as a diagnostic.
Assertions: >=300k params, decreasing loss, full fold sizes.

Usage: python -m scripts.run_exp174_t3_retriever_v2 --folds 0 1 --arms V2w4 V2w8
"""
import argparse
import json
import math
import pickle
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import scripts.exp69_contrastive_retrieval as e69
import scripts.exp70_union_reranker as e70
from scripts.exp66_visual_retrieval import neural_features
from scripts.run_exp166_t3_hungarian import (
    RUNS, EXP70, N_SEEN, fold_context, mouse_raw, shipped_seed, posterior,
    decode_mbr, stats, open_memo, eval_ocf_closed_bank,
)
from scripts.exp63_task3_retrieval import top

OUT = RUNS / 'exp174_t3_retriever_v2'
CACHE = OUT / 'cache'
N_WORKERS = 4
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
WINDOWS8 = [(3, 5), (5, 7), (7, 9), (9, 11), (11, 14), (14, 17), (17, 20), (20, 24)]


def features8(raw):
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in WINDOWS8], axis=-1)
    return np.sqrt(counts + .375).reshape(*raw.shape[:2], -1).astype('f')


class Block(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(p),
                               nn.Linear(d, d))

    def forward(self, x):
        return x + self.f(x)


class RetrieverV2(nn.Module):
    def __init__(self, width, n_classes, hidden=1024, out=256):
        super().__init__()
        self.n_classes = n_classes
        self.inp = nn.Sequential(nn.Dropout(.2), nn.Linear(width, hidden))
        self.blocks = nn.Sequential(Block(hidden, .3), Block(hidden, .3))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out))
        self.visual = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, out))
        self.glyph = nn.Embedding(n_classes, out)
        nn.init.zeros_(self.glyph.weight)
        self.log_scale = nn.Parameter(torch.tensor(math.log(12.)))

    def encode(self, x):
        return self.head(self.blocks(self.inp(x)))

    def forward(self, q, g, ink):
        query = F.normalize(self.encode(q), dim=-1)
        t = self.encode(g) + self.visual(ink)
        if len(g) == self.n_classes:
            t = t + self.glyph.weight
        templates = F.normalize(t, dim=-1)
        return self.log_scale.exp().clamp(max=40.) * query @ templates.T


EPOCHS = 14
BATCH = 256
NOISE = .25


def fit_bank_v2(bank, ink, rng):
    """Drop-in replacement for exp69.fit_bank (same bank format, same return)."""
    seed = int(rng.integers(1 << 31))
    torch.manual_seed(seed)
    n, width = bank[0][0].shape
    net = RetrieverV2(width, n).to(DEVICE)
    params = sum(p.numel() for p in net.parameters())
    assert params >= 300_000
    decay = [p for name, p in net.named_parameters() if p.ndim >= 2 and 'glyph' not in name]
    nodecay = [p for name, p in net.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=.05),
                             dict(params=nodecay, weight_decay=0.),
                             dict(params=[net.glyph.weight], weight_decay=.5)], lr=6e-4)
    steps_per_epoch = sum(math.ceil(len(b[0]) / BATCH) for b in bank)
    total = EPOCHS * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=6e-4, total_steps=total,
                                                pct_start=.1, anneal_strategy='cos')
    dev = [(q.to(DEVICE), g.to(DEVICE), torch.from_numpy((1. + m).astype('f')).to(DEVICE))
           for q, g, m, _ in bank]
    ink_d = ink.to(DEVICE)
    losses = []
    net.train()
    for epoch in range(EPOCHS):
        tot = cnt = 0.
        for e in rng.permutation(len(bank)):
            q, g, w = dev[e]
            for batch in np.array_split(rng.permutation(len(q)), math.ceil(len(q) / BATCH)):
                b = torch.from_numpy(batch).to(DEVICE)
                qb = q[b]
                qb = qb + NOISE * torch.randn_like(qb)
                logits = net(qb, g, ink_d)
                loss = (w[b] * F.cross_entropy(logits, b, reduction='none')).sum() / w[b].sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(batch)
                cnt += len(batch)
        losses.append(tot / cnt)
    print('v2 parameters', params, 'device', DEVICE, 'epoch losses',
          np.round(losses, 4).tolist(), flush=True)
    assert losses[-1] < losses[0], losses
    if DEVICE == 'mps':
        torch.mps.empty_cache()
    return net.cpu().eval(), losses


BLENDS = (.15, .30, .50)


def rescore_w(model, base, other, q, g, w):
    """exp70.rescore with the geometric blend weight of `other` as a parameter (.15 = shipped)."""
    if w == .15:
        return e70.rescore(model, base, other, q, g)[0]
    from scipy.special import softmax
    blend = softmax((1 - w) * np.log(np.maximum(base, 1e-30)) + w * np.log(np.maximum(other, 1e-30)), axis=1)
    ix, valid, x = e70.design(base, other, q, g)
    rows, cols = np.nonzero(valid)
    logit = np.full(ix.shape, -np.inf)
    logit[valid] = model.decision_function(x[valid])
    original = blend[rows, ix[rows, cols]]
    mass = np.where(valid, blend[np.arange(len(ix))[:, None], ix], 0).sum(1)
    from scipy.special import softmax as sm
    probs = sm(logit, axis=1)[valid] * mass[rows]
    revised = blend.copy()
    revised[rows, ix[rows, cols]] = .5 * original + .5 * probs
    return revised


def install_v2():
    e69.fit_bank = fit_bank_v2
    e70.fit_bank = fit_bank_v2


ARMS = {'V1': neural_features, 'V2w4': neural_features, 'V2w8': features8}


def run_fold(f, arms):
    install_v2()
    ctx = fold_context(f)
    n = ctx['n']
    memo = open_memo(f)
    memo.path = OUT / f'pairs_f{f}.npz'
    ids = ctx['ids']
    per_mouse, diag = {}, {}
    for mouse in ('mice1', 'mice2'):
        raw, train = mouse_raw(ctx, mouse)
        seed = shipped_seed(f, mouse)
        with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:
            scores = {'ctrl': z['score'].astype('f4')}
            p_ctrl = z['pred']
        preds = {}
        diag[mouse] = {}
        for arm in arms:
            t0 = time.time()
            fn = ARMS[arm]
            if arm == 'V1':
                # shipped exp70 ranker (EXP166 cache) + shipped Retriever (EXP167 seed-0 cache);
                # only the blend weight varies. Its .15 arm must equal exp70 exactly.
                model = pickle.load(open(RUNS / 'exp166_t3_hungarian' / 'cache' /
                                         f'ranker_f{f}_{mouse}.pkl', 'rb'))
                blob = torch.load(RUNS / 'exp167_t3_seed_ensemble' / 'cache' /
                                  f'net_f{f}_{mouse}_s{seed}.pt')
                net = e69.Retriever(blob['width'])
                net.load_state_dict(blob['state'])
                net.eval()
                losses = blob['losses']
            else:
                path = CACHE / f'ranker_{arm}_f{f}_{mouse}.pkl'
                if path.exists():
                    model = pickle.load(open(path, 'rb'))
                else:
                    model = e70.ranker(train, ctx['kernel'], ctx['ink'], seed + 1000, features_fn=fn)
                    pickle.dump(model, open(path, 'wb'))
                net, losses = e69.train_model(train, ctx['kernel'], ctx['ink'], seed, features_fn=fn)
            out, r1, r100 = {w: [] for w in BLENDS}, [], []
            for q, g, base in e69.episodes(train, [x[:, 3:4] for x in raw], ctx['kernel'], fn):
                with torch.no_grad():
                    other = posterior(net(q, g, ctx['ink']).numpy(), .36)
                rows = np.arange(n)[:, None]
                r1.append((other.argmax(1) == np.arange(n)).mean())
                r100.append((top(other, 100) == rows).any(1).mean())
                for w in BLENDS:
                    revised = rescore_w(model, base, other, q.numpy(), g.numpy(), w)
                    out[w].append(decode_mbr(revised, ctx['utility']))
            diag[mouse][arm] = dict(other_r1=float(np.mean(r1)), other_r100=float(np.mean(r100)),
                                    losses=[float(x) for x in losses])
            for w in BLENDS:
                key = arm if w == .15 else f'{arm}_b{w:g}'
                preds[key] = np.concatenate(out[w])
                if key == 'V1':
                    np.testing.assert_array_equal(ids[preds[key]], p_ctrl)
                s = eval_ocf_closed_bank(ids[preds[key]], np.tile(ids, 3), ctx['pix'], memo,
                                         n_workers=N_WORKERS)
                assert len(s) == 3 * N_SEEN
                scores[key] = s
                print(f'f{f} {mouse} {key}: {s.mean():.3f} vs ctrl {scores["ctrl"].mean():.3f}; '
                      f'standalone R@1 {np.mean(r1):.4f} R@100 {np.mean(r100):.4f}; '
                      f'{(ids[preds[key]] != p_ctrl).mean()*100:.1f}% rows changed; {time.time()-t0:.0f}s',
                      flush=True)
        np.savez_compressed(OUT / f'f{f}_{mouse}.npz',
                            **{f'pred_{k}': ids[v] for k, v in preds.items()},
                            **{f'score_{k}': v for k, v in scores.items()},
                            truth=np.tile(ids, 3))
        per_mouse[mouse] = scores
    report = dict(diagnostic=diag, arms={})
    for arm in [k for k in per_mouse['mice1'] if k != 'ctrl']:
        sub = {m: stats(sc[arm], sc['ctrl'], n, seed=174 + f) for m, sc in per_mouse.items()}
        both = lambda k: np.concatenate([per_mouse[m][k] for m in ('mice1', 'mice2')])
        sub['both'] = stats(both(arm), both('ctrl'), n, seed=174 + f)
        report['arms'][arm] = sub
    (OUT / f'f{f}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report['arms'], indent=1), flush=True)


def shipped_retriever_recall(f):
    """Diagnostic: standalone R@1/R@100 of the shipped exp69 Retriever (EXP167 seed-0 cache)."""
    from scripts.exp69_contrastive_retrieval import Retriever
    ctx = fold_context(f)
    n = ctx['n']
    res = {}
    for mouse in ('mice1', 'mice2'):
        raw, train = mouse_raw(ctx, mouse)
        blob = torch.load(RUNS / 'exp167_t3_seed_ensemble' / 'cache' /
                          f'net_f{f}_{mouse}_s{shipped_seed(f, mouse)}.pt')
        net = Retriever(blob['width'])
        net.load_state_dict(blob['state'])
        net.eval()
        r1, r100, b1, b100 = [], [], [], []
        rows = np.arange(n)[:, None]
        for q, g, base in e69.episodes(train, [x[:, 3:4] for x in raw], ctx['kernel']):
            with torch.no_grad():
                other = posterior(net(q, g, ctx['ink']).numpy(), .36)
            r1.append((other.argmax(1) == np.arange(n)).mean())
            r100.append((top(other, 100) == rows).any(1).mean())
            b1.append((base.argmax(1) == np.arange(n)).mean())
            b100.append((top(base, 100) == rows).any(1).mean())
        res[mouse] = dict(retriever_r1=float(np.mean(r1)), retriever_r100=float(np.mean(r100)),
                          base_r1=float(np.mean(b1)), base_r100=float(np.mean(b100)))
        print(f, mouse, res[mouse], flush=True)
    (OUT / f'shipped_recall_f{f}.json').write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--arms', nargs='+', default=['V2w4', 'V2w8'])
    ap.add_argument('--shipped-recall', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='tiny synthetic fit on demo-sized data')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.smoke:
        rng = np.random.default_rng(0)
        n, d = 300, 134 * 4
        g = torch.randn(n, d)
        bank = [(g + .5 * torch.randn(n, d), g, rng.random(n) < .5,
                 rng.integers(n, size=(n, 12))) for _ in range(2)]
        global EPOCHS
        EPOCHS = 3
        net, losses = fit_bank_v2(bank, torch.randn(n, 256), rng)
        print('smoke ok', losses, net(bank[0][0], bank[0][1], torch.randn(n, 256)).shape)
        return
    if args.shipped_recall:
        for f in args.folds:
            shipped_retriever_recall(f)
        return
    for f in args.folds:
        run_fold(f, args.arms)


if __name__ == '__main__':
    main()
