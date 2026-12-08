"""EXP167: 5-seed ensemble of the exp69 Retriever inside the exp70 Task3 stack.

Per mouse per fold: train the exp69 Retriever (train_model, >=300k params asserted
in fit_bank) with the shipped seed plus 4 more, average the `other` posteriors,
push the average through the unchanged exp70 rescore (cached exp70 ranker), then
decode with per-row MBR (A) and the EXP166 block-bijection arms (B, C, D@tau*).

Controls: exp70 shipped single-seed arm A (asserted reproduced by seed 0), and the
same EXP166 arm on the single-seed `revised`.

Usage: python -m scripts.run_exp167_t3_seed_ensemble [--folds 0 1]
"""
import argparse
import json
import time

import numpy as np
import torch

from scripts.exp69_contrastive_retrieval import Retriever
from scripts.run_exp166_t3_hungarian import (
    RUNS, EXP70, N_SEEN, fold_context, mouse_raw, shipped_seed, get_ranker,
    block_inputs, other_posteriors, rescore, train_model, decode_arms, decode_mbr,
    score_arm, stats, open_memo,
)
import scripts.run_exp166_t3_hungarian as exp166

OUT = RUNS / 'exp167_t3_seed_ensemble'
CACHE = OUT / 'cache'
N_SEEDS = 5
SEED_STRIDE = 7919


def seeds_for(f, mouse):
    s = shipped_seed(f, mouse)
    return [s + k * SEED_STRIDE for k in range(N_SEEDS)]


def get_net(ctx, mouse, train, seed):
    path = CACHE / f'net_f{ctx["f"]}_{mouse}_s{seed}.pt'
    if path.exists():
        blob = torch.load(path)
        net = Retriever(blob['width'])
        net.load_state_dict(blob['state'])
        return net.eval(), blob['losses']
    net, losses = train_model(train, ctx['kernel'], ctx['ink'], seed)
    params = sum(p.numel() for p in net.parameters())
    assert params >= 300_000, params
    assert losses[-1] < losses[0], losses
    width = net.encoder[1].in_features
    torch.save(dict(state=net.state_dict(), width=width, losses=losses, params=params), path)
    return net, losses


def run_fold(f, tau):
    ctx = fold_context(f)
    n = ctx['n']
    memo = open_memo(f)
    # this experiment's memo lives under its own run dir
    memo.path = OUT / f'pairs_f{f}.npz'
    taus = (tau,)
    per_mouse, losses_all = {}, {}
    for mouse in ('mice1', 'mice2'):
        t0 = time.time()
        raw, train = mouse_raw(ctx, mouse)
        model = get_ranker(ctx, mouse, train)
        blocks_in = block_inputs(ctx, raw, train)
        others, losses_all[mouse] = [], {}
        for seed in seeds_for(f, mouse):
            net, losses = get_net(ctx, mouse, train, seed)
            losses_all[mouse][seed] = [float(x) for x in losses]
            others.append(other_posteriors(net, blocks_in, ctx['ink']))
            print(f'f{f} {mouse} seed {seed} losses {np.round(losses, 4).tolist()}', flush=True)

        def revise(per_block_other):
            return [rescore(model, base, o, q.numpy(), g.numpy())[0]
                    for (q, g, base), o in zip(blocks_in, per_block_other)]

        single = revise(others[0])
        single_A = np.concatenate([decode_mbr(r, ctx['utility']) for r in single])
        with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(ctx['ids'][single_A], z['pred'])
        ens_other = [np.mean([o[b] for o in others], axis=0) for b in range(3)]
        ens = revise(ens_other)
        preds = {}
        for tag, rev in (('single', single), ('ens', ens)):
            for r in rev:
                for k, v in decode_arms(r, ctx['utility'], taus).items():
                    preds.setdefault(f'{tag}_{k}', []).append(v)
        preds = {k: np.concatenate(v) for k, v in preds.items()}
        np.testing.assert_array_equal(preds['single_A'], single_A)
        scores = {k: score_arm(v, ctx, memo) for k, v in preds.items()}
        assert all(len(v) == 3 * N_SEEN for v in scores.values())
        np.savez_compressed(OUT / f'f{f}_{mouse}.npz',
                            **{f'pred_{k}': ctx['ids'][v] for k, v in preds.items()},
                            **{f'score_{k}': v for k, v in scores.items()},
                            truth=np.tile(ctx['ids'], 3))
        per_mouse[mouse] = scores
        print(f'f{f} {mouse} ({time.time() - t0:.0f}s):',
              {k: round(float(v.mean()), 3) for k, v in scores.items()}, flush=True)
    report = dict(seeds={m: seeds_for(f, m) for m in per_mouse}, losses=losses_all, arms={})
    for arm in per_mouse['mice1']:
        entry = {}
        for ref in ('single_A', arm.replace('ens_', 'single_')):
            if ref == arm:
                continue
            sub = {m: stats(sc[arm], sc[ref], n, seed=167 + f) for m, sc in per_mouse.items()}
            both = lambda k: np.concatenate([per_mouse[m][k] for m in ('mice1', 'mice2')])
            sub['both'] = stats(both(arm), both(ref), n, seed=167 + f)
            entry[f'vs_{ref}'] = sub
        report['arms'][arm] = entry
    (OUT / f'f{f}.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    tau = json.loads((exp166.OUT / 'tau_selection.json').read_text())['selected_tau']
    for f in args.folds:
        run_fold(f, tau)


if __name__ == '__main__':
    main()
