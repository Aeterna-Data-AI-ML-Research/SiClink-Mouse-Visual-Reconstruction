"""Learn when an outside nominee is more likely than the decoder's rank-100 glyph."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.exp66_visual_retrieval import retrieve_repeat
from scripts.exp63_task3_retrieval import (
    RUNS, load_paths, make_fold_splits, prepare_stimuli, corrected_utility,
    ExactPairOCFMemo, read_recording, time_bank, time_components, view,
    score_time, add_evidence, posterior, top, eval_ocf_closed_bank,
    paired_sample_bootstrap_z,
)

OUT = RUNS / 'exp68_learned_gate'


def candidates(base, other):
    rows = np.arange(len(base))[:, None]
    first = np.argsort(-base, axis=1)[:,:200]
    secondary = top(other,200)
    inside = np.zeros_like(base,dtype=bool)
    inside[rows,first] = True
    allowed = ~inside[rows,secondary]
    # Select the 20 outsiders with strongest joint evidence from both retrievers.
    joint = np.where(allowed,base[rows,secondary]*other[rows,secondary],-1.)
    ix = np.take_along_axis(secondary,top(joint,20),axis=1)
    valid = ~inside[rows,ix]
    boundary = first[:,80:100]
    def log(v):
        return np.log(np.maximum(v,1e-28))
    common = [log(base.max(1)),log(other.max(1)),base[rows,first[:,:100]].sum(1),
              other[rows,top(other,100)].sum(1),allowed.mean(1),
              np.sqrt(base*other).sum(1)]
    def features(indices):
        a,b = log(base[rows,indices]),log(other[rows,indices])
        disagreement = b-a
        return np.stack([a,b,disagreement**2]+[np.broadcast_to(c[:,None],a.shape) for c in common]
                        +[disagreement*common[-1][:,None]],axis=-1)
    return first, ix, valid, features(ix), features(boundary)


def posteriors(train, queries, kernel, ink):
    profiles = [x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
    fit,days = zip(*(time_bank(x,p) for x,p in zip(train,profiles)))
    filters = time_components(days,'t3')
    for j,(trial,profile) in enumerate(zip(queries,profiles)):
        q,y = time_bank(trial,profile)
        base = posterior(add_evidence(view(fit,q,kernel,j)[2],
                         score_time(days,filters,y,kernel,j),.35),.36)
        yield base,retrieve_repeat(train,trial,j,ink)


def fit_gate(train,kernel,ink):
    samples = [[],[]]
    for hold in range(3):
        source = [np.delete(x,hold,axis=1) for x in train]
        queries = [x[:,hold:hold+1] for x in train]
        for base,other in posteriors(source,queries,kernel,ink):
            first,ix,valid,x,b = candidates(base,other)
            truth = np.arange(len(ix))[:,None]
            samples[0].append((x[valid],(ix==truth)[valid]))
            samples[1].append((b.reshape(-1,b.shape[-1]),(first[:,80:100]==truth).ravel()))
    models = []
    for group in samples:
        x,y = map(np.concatenate,zip(*group))
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300))
        model.fit(x,y)
        models.append(model)
    return models


def apply_gate(base,other,models):
    first,ix,valid,x,b = candidates(base,other)
    logits = models[0].decision_function(x.reshape(-1,x.shape[-1])).reshape(ix.shape)
    reference = models[1].decision_function(b[:,-1])
    margin = logits-reference[:,None]
    permit = valid & (margin>0)
    rows,cols = np.nonzero(permit)
    mixed = base.copy()
    # Express odds relative to the decoder's rank-100 decision boundary.
    revised = base[rows,first[rows,99]] * np.exp(np.minimum(margin[rows,cols],5))
    mixed[rows,ix[rows,cols]] = np.minimum(revised,base[rows,first[rows,19]])
    active = permit.any(1)
    mixed[active] /= mixed[active].sum(1,keepdims=True)
    hits = (top(mixed,100)==np.arange(len(base))[:,None]).any(1)
    old = (first[:,:100]==np.arange(len(base))[:,None]).any(1)
    return mixed,active,hits,old

def run(f):
    root = load_paths().official
    img = np.load(root/'train/pictures.npz')['images']
    pix = ((img >= 128)*255).astype('B')
    sp = make_fold_splits(img, seed=0)[f]
    ids = sp.seen_targets
    n = len(ids)
    assert (len(sp.unseen_targets), n, 3*n) == (340, 2408, 7224)
    ink = pix[ids].reshape(n,16,4,16,4).mean((2,4)).reshape(n,-1).astype('f')
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink,axis=1,keepdims=True), 1e-8)
    kernel, _ = prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u = np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy', mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z:
        utility = corrected_utility(u, dict(z))
    blocks = json.loads((root/'catalog.json').read_text())['blocks']
    memo = ExactPairOCFMemo(RUNS/'exp67_gated_retrieval'/f'pairs_f{f}.npz')
    memo.path = OUT/f'pairs_f{f}.npz'
    vectors = []
    for mouse in ('mice1','mice2'):
        raw = [read_recording(root, next(e for e in blocks if e['split']=='train' and
               (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        train = [x[:,:3] for x in raw]
        models = fit_gate(train,kernel,ink)
        records = []
        for base,other in posteriors(train,[x[:,3:4] for x in raw],kernel,ink):
            mixed,active,hits,old = apply_gate(base,other,models)
            control = ids[np.argmax(base @ utility.T,axis=1)]
            pred = control.copy()
            if active.any():
                pred[active] = ids[np.argmax(mixed[active] @ utility.T,axis=1)]
            records.append((pred,control,active,hits,old))
        pred,control,active,hits,old = map(np.concatenate,zip(*records))
        with np.load(RUNS/'exp50_reliable_time'/f't3_0.35_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(control,z['pred'])
            truth,baseline = z['truth'],z['scores']
        np.testing.assert_array_equal(truth,np.tile(ids,3))
        scores = eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=6)
        assert len(scores)==7224
        vectors.append((scores,baseline,hits,old,active,pred!=control))
        np.savez_compressed(OUT/f'f{f}_{mouse}.npz',scores=scores,baseline=baseline,
                            hits=hits,old=old,active=active,pred=pred,truth=truth)
        print(f,mouse,flush=True)
    score,baseline,hit,old,active,changed = np.concatenate(vectors,axis=1)
    report = dict(active=int(active.sum()),changed=int(changed.sum()),gained=int((hit>old).sum()),
                  lost=int((hit<old).sum()))
    for name,a,b in [('recall',100*hit,100*old),('ocf',score,baseline)]:
        report[name] = dict(base=float(b.mean()),candidate=float(a.mean()),
            **paired_sample_bootstrap_z(a.reshape(6,n).mean(0),b.reshape(6,n).mean(0),seed=68+f))
    (OUT/f'f{f}.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    demo = load_block(load_paths().demo/'train/mice1/session1.npz',134,[(i,i+1) for i in range(25)])
    sample = np.resize(demo['X'],(240,4,134,25))
    ink = np.random.default_rng(68).normal(size=(240,16)).astype('f')
    p = retrieve_repeat([sample[:,:2]]*3,sample[:,2:3],0,ink)
    first,ix,valid,x,b = candidates(p,np.roll(p,23,axis=1))
    assert np.isfinite(x).all() and np.isfinite(b).all() and valid.any()
    for fold in (0,1):
        run(fold)
