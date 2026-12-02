"""Identity-specific neural likelihoods with shrinkage toward visual families."""
import json
import numpy as np
from scipy.linalg import eigh
import torch

from scripts.exp78_response_landmarks import (
    RUNS, ExactPairOCFMemo, add_evidence, evidence, load_block, load_paths, make_fold_splits,
    neural_features, paired_sample_bootstrap_z, posterior, prepare_stimuli, read_recording,
    score_choices, time_bank,
)

OUT = RUNS / 'exp80_glyph_experts'
ARMS = ('exp79', 'global', 'family', 'individual')
FAMILIES = ('sparse horizontal gap', 'sparse balanced', 'sparse vertical gap',
            'dense horizontal gap', 'dense balanced', 'dense vertical gap')


def morphology(images):
    ink = np.asarray(images, dtype=np.float32) / 255
    cols = ink.mean(1)
    rows = ink.mean(2)
    def valley(profiles):
        # Compare central ink with two flanking bands, normalized for overall density.
        center = profiles[:, 28:36].mean(1)
        flanks = (profiles[:, 12:24].mean(1) + profiles[:, 40:52].mean(1)) * .5
        return (flanks-center) / np.maximum(.05, profiles.mean(1))
    return ink.mean((1,2)), valley(cols) - valley(rows)


def family_labels(source_images, candidate_images):
    density, layout = morphology(source_images)
    cut = np.median(density)
    boundaries = np.quantile(layout, [1/3, 2/3])
    def assign(images):
        d, balance = morphology(images)
        return 3*(d > cut).astype(int) + np.searchsorted(boundaries, balance)
    return assign(source_images), assign(candidate_images)


def standardized(raw):
    x = neural_features(raw)
    return (x - x.mean((0,1))) / np.maximum(x.std((0,1)), .12)


def known_likelihoods(train, query, families, session=None):
    days = [standardized(raw) for raw in train]
    means = np.stack([x.mean(1) for x in days])
    n, width = means.shape[1:]
    pooled = means.mean(0)
    scatter = np.zeros((width, width), dtype=np.float64)
    within = np.zeros_like(scatter)
    for x, mean in zip(days, means):
        err = (x-mean[:,None]).reshape(-1,width)
        within += err.T @ err / (n*(x.shape[1]-1)*len(days))
        scatter += mean.T @ mean / (n*len(days))
    consistent = (len(days)*(pooled.T @ pooled)/n - scatter)/(len(days)-1)
    cov = .65*within + .35*np.diag(within.diagonal()) + .05*np.eye(width)
    _, basis = eigh(consistent, cov, subset_by_index=[max(0,width-32), width-1])
    basis = basis.astype('f')
    centroids = means @ basis
    center = centroids.mean(0)
    repeat_var = np.mean([(x @ basis).var(axis=1, ddof=1) for x in days], axis=0)
    # Across-day variance includes finite-repeat noise from estimation of the means.
    drift = centroids.var(0,ddof=1) - repeat_var / train[0].shape[1]
    raw_var = drift + repeat_var / query.shape[1]
    if session is None:
        obs = standardized(query).mean(1) @ basis
    else:
        src = neural_features(train[session])
        query_features = (neural_features(query)-src.mean((0,1))) / np.maximum(src.std((0,1)),.12)
        obs = query_features.mean(1) @ basis
        center = .5*centroids[session] + .5*center
        session_var = (days[session] @ basis).var(1,ddof=1)
        raw_var = .5*(session_var+repeat_var) / query.shape[1]
    global_var = np.maximum(raw_var.mean(0), .05)
    family_var = np.empty_like(raw_var)
    for family in np.unique(families):
        members = families == family
        family_var[members] = .5*global_var + .5*raw_var[members].mean(0)
    individual_var = .75*family_var + .25*raw_var
    alternatives = []
    for var in (np.broadcast_to(global_var,center.shape), family_var, individual_var):
        var = np.maximum(var, .25*global_var)
        precision = 1/var
        score = obs @ (center*precision).T - .5*(obs**2) @ precision.T
        score -= .5*(center**2*precision + np.log(var)).sum(1)
        alternatives.append(score)
    return alternatives


def run_task2(fold, root, images, split, entries, verifier=None):
    task = "t2" if verifier is None else "verify"
    ids = split.seen_targets
    assert (len(ids), len(split.unseen_targets)) == (2408,340)
    kernel, _ = prepare_stimuli(images[ids], images[split.unseen_targets])
    families, _ = family_labels(images[ids], images[ids])
    utility = np.load(RUNS/'exp40_expected_utility'/f'utility_f{fold}.npy', mmap_mode='r')
    memo = ExactPairOCFMemo(RUNS/'exp78_response_landmarks'/f'pairs{fold}.npz')
    memo.path = OUT/f'{task}pairs{fold}.npz'
    reference = np.load(RUNS/'exp78_response_landmarks'/f'fold{fold}.npz')['scores'][:,0]
    values, identities, top100, final_choices = [], [], [], []
    for m, mouse in enumerate(('mice1','mice2')):
        recordings = [read_recording(root, next(e for e in entries if e['split']=='train'
                      and (e['mouse'],e['session'])==(mouse,day)))[0][ids]
                      for day in [*split.train_sessions,split.heldout_session]]
        train, query = [x[:,:3] for x in recordings[:3]], recordings[-1]
        assert query.shape[:2] == (2408,4)
        profiles = [x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit, days = zip(*(time_bank(x,p) for x,p in zip(train,profiles)))
        q, timeline = time_bank(query,np.mean(profiles,0))
        base = evidence(fit,days,q,timeline,kernel,train,query,images[ids],760+2*fold+m)[1]
        if verifier is None:
            signals = known_likelihoods(train,query,families)
        else:
            signals = verifier(train,query,images[ids],families,kernel,760+2*fold+m)
        probs = [posterior(base,.2), *[posterior(add_evidence(base,s,.15),.2) for s in signals]]
        choices = [(p @ utility.T).argmax(1) for p in probs]
        scores,_ = score_choices([ids[c] for c in choices],ids,images,memo)
        np.testing.assert_array_equal(scores[0],reference[m])
        values.append(scores)
        identities.append([p.argmax(1) for p in probs])
        final_choices.append(choices)
        top100.append([(np.argpartition(p,-100,axis=1)[:,-100:]==np.arange(len(ids))[:,None]).any(1) for p in probs])
        print('verified Task 2', fold, mouse, flush=True)
    save_results(task,fold,ids,families,values,identities,final_choices,top100)


def save_results(task,fold,ids,families,values,identities,choices,top100):
    # All rows passed here are in gallery order, including after unshuffling Task 1.
    values = np.asarray(values)
    hits = np.asarray(identities) == np.arange(len(ids))
    final_hits = np.asarray(choices) == np.arange(len(ids))
    scores = values.mean(0, dtype=np.float64)
    assert values.shape == ({'t1':8,'t2':2,'t3':6,'verify':2,'radical':8}[task],4,len(ids))
    assert np.isfinite(values).all()
    result = {}
    for i, arm in enumerate(ARMS):
        result[arm] = dict(ocf=float(scores[i].mean()), top1=float(hits[:,i].mean()),
                           chosen_accuracy=float(final_hits[:,i].mean()), top100=float(np.asarray(top100)[:,i].mean()),
                           **paired_sample_bootstrap_z(scores[i],scores[0],seed=80+fold))
    np.savez_compressed(OUT/f'{task}_{fold}.npz',ids=ids,families=families,values=values,
                        identities=identities,choices=choices,top100=top100)
    (OUT/f'{task}_{fold}.json').write_text(json.dumps(result,indent=2))
    print(task,fold,[(arm, round(result[arm]['ocf'],3)) for arm in ARMS],flush=True)


def demo():
    root = load_paths().demo
    images = np.load(root/'train/pictures.npz')['images']
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['blocks'] if e['split']=='train')
    data = load_block(root/entry['path'],entry['n_units'],windows=[(i,i+1) for i in range(25)])
    raw = np.repeat(data['X'].reshape(-1,1,entry['n_units'],25),4,axis=1)
    families,_ = family_labels(images[:len(raw)],images[:len(raw)])
    for scores in known_likelihoods([raw[:,:3],raw[:,:3]],raw,families):
        assert scores.shape == (len(raw),len(raw)) and np.isfinite(scores).all()


if __name__=='__main__':
    torch.set_num_threads(4)
    demo()
    root = load_paths().official
    raw = np.load(root/'train/pictures.npz')['images']
    images = np.uint8(raw>=128)*255
    entries = json.loads((root/'catalog.json').read_text())['blocks']
    for fold, split in enumerate(make_fold_splits(raw,seed=0)):
        run_task2(fold,root,images,split,entries)
