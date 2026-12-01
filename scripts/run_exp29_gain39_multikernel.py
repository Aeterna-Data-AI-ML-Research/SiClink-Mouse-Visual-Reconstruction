"""Nested Task 3 multi-kernel comparison for mice1, the previously flagged slot."""
import json

import numpy as np

from scripts.run_exp28_step0_cp3_clear import blend_kernels, make_vis_kern
from scripts.run_exp29_gain39_timing import gain_ll, load_train, rich_kernel
from siclink.exp28_krr_assign.features import assign, krr, reliability
from siclink.exp28_krr_assign.stage2b_common import MEMO
from siclink.exp28_krr_assign.vision_features import extract_convnext_raw
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def assignments(sessions, kern, hold):
    # Stable sample-ID order: outer trial is always 3; inner validation uses 2.
    fits = [x[:,:hold] for x in sessions]
    means = [x.mean(1) for x in fits]
    gains = [m.mean(0) for m in means]
    pooled, _ = krr(np.mean([m/np.maximum(g,.001) for m,g in zip(means,gains)],axis=0),kern)
    preds = []
    for fit, mean, gain, session in zip(fits,means,gains,sessions):
        rate = .5*(krr(mean,kern)[0] + pooled*gain)
        weight = reliability(mean, fit[:,0], kern, power=.5)
        preds.append(assign(gain_ll(session[:,hold], rate, weight)))
    return np.concatenate(preds)


def main():
    paths = load_paths()
    demo = next(iter(load_train(paths.demo).values()))['X']
    assert len(demo) and demo.shape[1] % 6 == 0
    blocks = load_train(paths.official)
    pics = np.load(paths.official/'train/pictures.npz')['images']
    pixels = ((pics >= 128)*255).astype(np.uint8)
    features = extract_convnext_raw(pixels.astype(np.float32)/255, tag='GT2748')
    out = paths.runs/'exp29_gain39_multikernel'
    out.mkdir(exist_ok=True)
    memo = ExactPairOCFMemo(MEMO)
    memo.path = out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    for fold, split in enumerate(make_fold_splits(pics, seed=0)[:2]):
        ids = split.seen_targets
        assert len(ids)==2408 and len(split.unseen_targets)==340
        sessions = []
        for s in split.train_sessions:
            b = blocks['mice1', s]
            order = np.lexsort((b['ids'].astype(str),b['y']))
            assert np.array_equal(b['y'][order],np.repeat(np.arange(len(pics)),4))
            sessions.append(b['X'][order].reshape(len(pics),4,-1)[ids])
        truth = np.tile(np.arange(len(ids)),len(sessions))
        assert len(truth)==7224
        base = rich_kernel(pixels[ids].astype(np.float32)/255)
        vision, _ = make_vis_kern(features[ids],128,1.)
        kernels = {0.:base}
        for alpha in (.15,.3,.5):
            kernels[alpha] = blend_kernels(base['K_tt'],vision['K_tt'],alpha)
        inner = {alpha:float(np.mean(assignments(sessions,k,2)==truth)) for alpha,k in kernels.items()}
        alpha = max(inner,key=inner.get)
        baseline = assignments(sessions,base,3)
        candidate = assignments(sessions,kernels[alpha],3) if alpha else baseline
        result = dict(n=len(truth),alpha=alpha,inner_accuracy=inner)
        print(fold,result,flush=True)
        scores = [eval_ocf_closed_bank(ids[pred],ids[truth],pixels,memo,n_workers=4) for pred in (baseline,candidate)]
        pair = paired_sample_bootstrap_z(scores[1],scores[0],seed=42)
        result.update(ocf=[float(v.mean()) for v in scores],z=pair['z'],ci95=pair['ci95'])
        (out/f'mice1_f{fold}.json').write_text(json.dumps(result,indent=2))
        print(fold,result,flush=True)


if __name__=='__main__':
    main()
