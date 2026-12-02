"""Fit a different local image-to-spike encoder for each novel candidate glyph."""
import json
import numpy as np
from scipy.linalg import solve

from scripts.exp56_render_eval import (
    OUT as FONT_RUN, SpatialEvidence, estimates, latency_features, load_paths,
    make_kernel, pair_utility_matrix, posterior, read_recording, refine_unseen,
    rich_features, sources, spatial_operators,
)
from scripts.exp77_exact import batch_score
from scripts.exp79_font_raster import published, render
from scripts.exp80_glyph_experts import OUT, RUNS, add_evidence, family_labels, save_results


def weights(kernel, train, target):
    # Intercept is unpenalized: each output row sums to one.
    tt = kernel['K_tt'][np.ix_(train, train)]
    ct = kernel['K_ct'][np.ix_(target, train)]
    rhs = np.column_stack([ct.T, np.ones(len(train))])
    solution = solve(tt + np.eye(len(train)), rhs, assume_a='pos')
    wi = solution[:, :-1].T
    bias = solution[:, -1]
    return wi + (1-wi.sum(1,keepdims=True))*bias / bias.sum()


def local_encoders(kernel, train_labels, candidate_labels):
    nt, nc = len(train_labels), len(candidate_labels)
    train, target = np.arange(nt), np.arange(nc)
    global_weights = weights(kernel,train,target)
    family_weights = global_weights.copy()
    for group in np.unique(candidate_labels):
        rows = target[candidate_labels==group]
        cols = train[train_labels==group]
        if len(cols) > 1:
            family_weights[rows] = 0
            family_weights[np.ix_(rows, cols)] = weights(kernel,cols,rows)
    local = np.zeros_like(global_weights)
    k = min(96, nt)
    for i, row in enumerate(kernel['K_ct']):
        neighbors = np.argpartition(row, -k)[-k:]
        local[i, neighbors] = weights(kernel,neighbors,[i])[0]
    for matrix in (global_weights, family_weights, local):
        np.testing.assert_allclose(matrix.sum(1),1,atol=1e-6)
    return [a.astype('f') for a in (global_weights,family_weights,local)]


def infer(train, queries, kernel, ops, encoders, utility, repeats, reference_op=None):
    profiles = [x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
    fit = [latency_features(x,p) for x,p in zip(train,profiles)]
    query = [latency_features(x,p) for x,p in zip(queries,profiles)]
    rates, reliability, _ = estimates(fit,kernel,None)
    model = SpatialEvidence(fit,kernel,ops)
    auxiliary = [model.score(x,i,reliability[i],True) for i,x in enumerate(query)]
    _, base = refine_unseen([x.sum(1) for x in query],rates,reliability,auxiliary,repeats,True)
    predictions, post_tops, shortlists = [], [], []
    for i, obs in enumerate(query):
        center = .5*(model.standard[i].mean(1) + model.pooled)
        cov = .5*(model.covs[i] + np.mean(model.covs,axis=0))
        cov = .6*cov + .4*np.diag(np.maximum(cov.diagonal(),.1)) + .03*np.eye(len(cov))
        norm = np.sqrt(reliability[i])
        q = (2*np.sqrt(obs+.375).mean(1) - model.gains[i])/model.scales[i]
        q = solve(cov,(q*norm).T,assume_a='pos').T
        logits = [base[i]]
        if reference_op is not None:
            reference_signal = q @ ((reference_op @ center)*norm).T
            correction_scale = .5*base[i].std(1,keepdims=True) / np.maximum(reference_signal.std(1,keepdims=True),1e-8)
        for op in encoders:
            signal = q @ ((op @ center)*norm).T
            if reference_op is None:
                logits.append(add_evidence(base[i],signal,.15))
            else:
                change = signal-reference_signal
                logits.append(base[i]+correction_scale*(change-change.mean(1,keepdims=True)))
        probabilities = [posterior(s,.22) for s in logits]
        predictions.append([(p @ utility.T).argmax(1) for p in probabilities])
        post_tops.append([p.argmax(1) for p in probabilities])
        shortlists.append([np.argpartition(p,-100,axis=1)[:,-100:] for p in probabilities])
    return np.array(predictions), np.array(post_tops), np.array(shortlists)


def exact_scores(choices, truth, archive, rendered, targets):
    lookup = {}
    if archive is not None:
        lookup = {(int(c),int(t)): float(s) for c,t,s in zip(archive['choice'].flat,archive['truth'].flat,
                                                              archive['candidate'].flat)}
    pairs = {(int(c),int(t)) for block, labels in zip(choices,truth) for decision in block
             for c,t in zip(decision,labels)}
    missing = sorted(pairs - lookup.keys())
    if missing:
        i,j = np.asarray(missing).T
        observed = batch_score(rendered[i],targets[j])
        lookup.update(zip(missing,observed))
    scores = np.array([[[lookup[int(c),int(t)] for c,t in zip(decision,labels)] for decision in block]
                       for block,labels in zip(choices,truth)])
    if archive is not None:
        np.testing.assert_allclose(scores[:,0],archive['candidate'],rtol=0,atol=1e-5)
    return scores


def run(fold, images, unseen, root, entries, codes, config, structure=None):
    ids = np.setdiff1d(np.arange(len(images)),unseen)
    assert (len(unseen),len(ids)) == (340,2408)
    pix = np.uint8(images>=128)*255
    if fold >= 4:
        with np.load(FONT_RUN/'rendered.npz') as z:
            part = slice((fold-4)*340,(fold-3)*340)
            np.testing.assert_array_equal(z['ids'][part],unseen)
            decoder_gallery = z['published'][part]
    else:
        decoder_gallery = published(codes[unseen])
    rendered = np.uint8(render(codes[unseen],config)>=128)*255
    extended = np.concatenate([pix,decoder_gallery]).astype('f')/255
    unknown_rows = len(pix)+np.arange(340)
    kernel = make_kernel(rich_features(extended),ids,unknown_rows)
    ops = spatial_operators(extended,ids,unknown_rows,kernel)
    groups, target_groups = family_labels(pix[ids],decoder_gallery)
    if structure is None:
        encoders = local_encoders(kernel,groups,target_groups)
        reference_op = None
    else:
        reference_op, encoders = structure(kernel,codes[ids],codes[unseen])
    forest_dir = RUNS / ('exp44_unseen_utility' if fold >= 4 else 'exp40_expected_utility')
    with np.load(forest_dir/f'forest_f{fold}.npz') as z:
        utility = pair_utility_matrix(decoder_gallery,dict(z))
    actual, decisions, tops, hits = [], [], [], []
    for m, mouse in enumerate(('mice1','mice2')):
        raw = [read_recording(root,next(e for e in entries if e['split']=='train'
               and (e['mouse'],e['session'])==(mouse,f'session{day}')))[0] for day in range(1,5)]
        order = np.stack([np.random.default_rng(3200+100*fold+10*m+i).permutation(340) for i in range(4)])
        choices, top1, top100 = infer([x[ids] for x in raw],[x[unseen[o]] for x,o in zip(raw,order)],
                                      kernel,ops,encoders,utility,4,reference_op)
        del raw
        actual.extend(order)
        decisions.extend(choices)
        tops.extend(top1)
        hits.extend((top100==order[:,None,:,None]).any(3))
        print('Task 1 decoded',fold,mouse,flush=True)
    actual, decisions = np.array(actual), np.array(decisions)
    if fold >= 4:
        with np.load(RUNS/'exp79_font_raster'/'high_resolution'/f'fold{fold}.npz') as archive:
            np.testing.assert_array_equal(decisions[:,0],archive['choice'])
            np.testing.assert_array_equal(actual,archive['truth'])
            scores = exact_scores(decisions,actual,archive,rendered,pix[unseen])
    elif structure is not None:
        with np.load(OUT/f't1_{fold}.npz') as z:
            archive = dict(truth=actual, choice=np.take_along_axis(z['choices'][:,0],actual,axis=1),
                           candidate=np.take_along_axis(z['values'][:,0],actual,axis=1))
            np.testing.assert_array_equal(decisions[:,0],archive['choice'])
            scores = exact_scores(decisions,actual,archive,rendered,pix[unseen])
    else:
        scores = exact_scores(decisions,actual,None,rendered,pix[unseen])
    order = np.argsort(actual,axis=1)[:,None,:]
    def align(x):
        return np.take_along_axis(np.asarray(x), order, axis=2)
    save_results('t1' if structure is None else 'radical',fold,unseen,target_groups,align(scores),align(tops),align(decisions),align(hits))


if __name__ == '__main__':
    paths = load_paths()
    img = np.load(paths.demo/'train/pictures.npz')['images']
    f = rich_features(img.astype('f')/255)
    k = make_kernel(f,np.arange(3),np.array([3]))
    group, candidate = family_labels(img[:3],img[3:4])
    local_encoders(k,group,candidate)
    images = np.load(paths.official/'train/pictures.npz')['images']
    entries = json.loads((paths.official/'catalog.json').read_text())['blocks']
    codes = np.load(FONT_RUN/'mapping.npz')['code']
    config = json.loads((RUNS/'exp79_font_raster'/'high_resolution'/'config.json').read_text())['config']
    import argparse
    from siclink.validation import make_fold_splits
    parser = argparse.ArgumentParser()
    parser.add_argument('--reserve', action='store_true')
    if parser.parse_args().reserve:
        groups = [(f, split.unseen_targets) for f,split in enumerate(make_fold_splits(images,seed=0)[:2])]
    else:
        groups = enumerate(sources(images),4)
    for fold, group in groups:
        run(fold,images,group,paths.official,entries,codes,config)
