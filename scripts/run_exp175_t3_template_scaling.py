"""EXP175: Task-3 template-scaling diagnostic (is T3 limited by template noise or query noise?).

The shipped T3 base posterior (view Gaussian + Poisson gain LL + GEVP time term, the
`base` of exp69/exp70) is rebuilt with fewer template trials, then decoded alone with
the shipped per-row MBR:
  - k same-session repeats per glyph: 2 or 3 (repeats 0..k-1; the query is repeat 3)
  - k3_n4: the fold's held-out session (never a T3 query here) added as a 4th gallery
    session, as on the T3 test
  - n sessions in the gallery: 2 or 3 (the query's own session is always included;
    with 2 sessions every query session is paired with each other session in turn and
    the results averaged)
Readout per arm: exact OCF (PNG parity memo), R@1, R@20, R@100.
If OCF still climbs steeply from (k2,n2) to (k3,n3), better template estimation
(shrinkage, pooling, more trials at test time: the test has 4 repeats x 4 sessions)
has headroom. If it is flat, single-trial query noise dominates and T3 primary-model
work should stop.

Decode-only diagnostic; no selection, no package.
Usage: python -m scripts.run_exp175_t3_template_scaling --folds 0 1
"""
import argparse
import itertools
import json
import time

import numpy as np

from scripts.exp69_contrastive_retrieval import episodes
from scripts.exp63_task3_retrieval import top
from scripts.run_exp166_t3_hungarian import (
    RUNS, EXP70, N_SEEN, fold_context, mouse_raw, decode_mbr, open_memo,
    eval_ocf_closed_bank,
)

OUT = RUNS / 'exp175_t3_template_scaling'


def readout(ctx, memo, preds, bases):
    ids, n = ctx['ids'], ctx['n']
    pred = np.concatenate(preds)
    truth = np.tile(ids, len(preds))
    s = eval_ocf_closed_bank(ids[pred], truth, ctx['pix'], memo, n_workers=4)
    rows = np.arange(n)[:, None]
    rec = {k: float(np.mean([(top(b, k) == rows).any(1).mean() for b in bases])) for k in (20, 100)}
    r1 = float(np.mean([(b.argmax(1) == np.arange(n)).mean() for b in bases]))
    return dict(ocf=float(s.mean()), r1=r1, r20=rec[20], r100=rec[100], rows=int(len(s)))


def run_fold(f):
    ctx = fold_context(f)
    memo = open_memo(f)
    memo.path = OUT / f'pairs_f{f}.npz'
    report = {}
    for mouse in ('mice1', 'mice2'):
        raw, _ = mouse_raw(ctx, mouse)
        report[mouse] = {}
        for k in (2, 3):
            for nsess in (2, 3):
                t0 = time.time()
                preds, bases = [], []
                for subset in itertools.combinations(range(3), nsess):
                    train = [raw[s][:, :k] for s in subset]
                    queries = [raw[s][:, 3:4] for s in subset]
                    for j, (_, _, base) in enumerate(episodes(train, queries, ctx['kernel'])):
                        # with nsess == 2 each session appears in 2 subsets: keep every block
                        bases.append(base)
                        preds.append(decode_mbr(base, ctx['utility']))
                arm = f'k{k}_n{nsess}'
                report[mouse][arm] = readout(ctx, memo, preds, bases)
                print(f'f{f} {mouse} {arm}: {report[mouse][arm]} ({time.time()-t0:.0f}s)', flush=True)
        # 4th gallery session: the fold's held-out session (never a T3 query here), as on
        # the T3 test where all 4 sessions are in the gallery.
        root, blocks, sp, ids = ctx['root'], ctx['blocks'], ctx['sp'], ctx['ids']
        from scripts.run_exp166_t3_hungarian import read_recording
        extra = read_recording(root, next(e for e in blocks if e['split'] == 'train' and
                               (e['mouse'], e['session']) == (mouse, sp.heldout_session)))[0][ids]
        for tag in ('k3_n4',):
            t0 = time.time()
            train = [x[:, :3] for x in raw] + [extra[:, :3]]
            queries = [x[:, 3:4] for x in raw] + [extra[:, :1]]
            preds, bases = [], []
            for j, (_, _, base) in enumerate(episodes(train, queries, ctx['kernel'])):
                if j < 3:
                    bases.append(base)
                    preds.append(decode_mbr(base, ctx['utility']))
            report[mouse][tag] = readout(ctx, memo, preds, bases)
            print(f'f{f} {mouse} {tag}: {report[mouse][tag]} ({time.time()-t0:.0f}s)', flush=True)
        # sanity: the full arm's base decode must equal exp69/exp50 base control
        with np.load(RUNS / 'exp50_reliable_time' / f't3_0.35_f{f}_{mouse}.npz') as z:
            report[mouse]['k3_n3']['exp50_base_ocf'] = float(z['scores'].mean())
        with np.load(EXP70 / f'f{f}_{mouse}.npz') as z:
            report[mouse]['shipped_exp70_ocf'] = float(z['score'].mean())
    (OUT / f'f{f}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in args.folds:
        run_fold(f)


if __name__ == '__main__':
    main()
