"""Transfer the Exp29 rank-eight noise correction to cross-day four-trial groups."""
import json

import numpy as np

from scripts.run_exp29_gain39_t3 import population_correction
from scripts.run_exp29_gain39_timing import evaluate, gain_ll, load_train, recall, rich_kernel, timing_term
from siclink.exp28_krr_assign.features import assign, krr, reliability
from siclink.exp28_krr_assign.stage2b_common import MEMO
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def transfer(fit, observed, kernel, timing_weight):
    means = np.mean([x.mean(1) for x in fit],axis=0)
    first = np.mean([x[:,0] for x in fit],axis=0)
    w = reliability(means,first,kernel)
    rate = .75*krr(means,kernel)[0]+.25*means
    gain = np.clip((observed.mean((0,1))+.001)/(rate.mean(0)+.001),.25,4)
    rate *= gain
    counts = observed.sum(1)
    base = gain_ll(counts,rate,w)
    timing = base + timing_weight * timing_term(counts,rate,w)
    # Center noise within each source day and glyph; each row has three repeats.
    # Sum individual trial corrections before the one-to-one group assignment.
    flats = observed.reshape(-1, observed.shape[-1])
    correction = population_correction(np.concatenate(fit),flats,rate,w)
    group = correction.reshape(len(observed),observed.shape[1],len(rate)).sum(1)
    return [assign(s) for s in (base,timing,timing+group)]


def main():
    paths = load_paths()
    demo = next(iter(load_train(paths.demo).values()))['X']
    check = population_correction(np.stack((demo,demo[::-1]),axis=1),demo,demo+1,np.ones(demo.shape[1]))
    assert np.isfinite(check).all()
    blocks = load_train(paths.official)
    pics = np.load(paths.official/'train/pictures.npz')['images']
    pixels = ((pics>=128)*255).astype(np.uint8)
    out = paths.runs/'exp30_t2_noise_transfer'
    memo = ExactPairOCFMemo(MEMO)
    memo.path = out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    for fold,split in enumerate(make_fold_splits(pics,seed=0)[:2]):
        ids = split.seen_targets
        assert len(ids)==2408 and len(split.unseen_targets)==340
        kernel = rich_kernel(pixels[ids].astype(np.float32)/255)
        for mouse in ('mice1','mice2'):
            path = out/f'{mouse}_f{fold}.json'
            if path.exists():
                continue
            sessions = []
            for s in [*split.train_sessions,split.heldout_session]:
                b = blocks[mouse,s]
                order = np.lexsort((b['ids'].astype(str),b['y']))
                assert np.array_equal(b['y'][order],np.repeat(np.arange(len(pics)),4))
                sessions.append(b['X'][order].reshape(len(pics),4,-1)[ids])
            fit = [x[:,:3] for x in sessions[:-1]]
            assert sum(len(x) for x in fit)==7224
            inner,term = evaluate(fit[:2],fit[2],kernel)
            weight = max((0,-.5,.5,1.),key=lambda t:recall(inner+t*term))
            preds = transfer(fit,sessions[-1],kernel,weight)
            scores = [eval_ocf_closed_bank(ids[p],ids,pixels,memo,n_workers=3) for p in preds]
            values = [float(s.mean(dtype=np.float64)) for s in scores]
            old = json.loads((paths.runs/'exp29_gain39_timing'/path.name).read_text())
            assert np.allclose(values[:2],old['ocf'],rtol=0,atol=1e-5)
            result = dict(n=len(ids),weight=weight,ocf=values)
            for key,control in zip(('vs_notebook','vs_timing'),scores[:2]):
                result[key] = paired_sample_bootstrap_z(scores[2],control,seed=42)
            path.write_text(json.dumps(result,indent=2))
            print(mouse,fold,result,flush=True)


if __name__=='__main__':
    main()
