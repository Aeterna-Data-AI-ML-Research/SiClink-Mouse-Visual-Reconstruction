"""Single-trial glyph likelihoods using same-day repeat statistics."""
import json
import numpy as np
import torch
from scipy.special import softmax

from scripts.exp70_union_reranker import (
    OUT as CONTROL, corrected_utility, episodes, ranker, rescore, train_model,
)
from scripts.exp80_glyph_experts import (
    RUNS, OUT, ExactPairOCFMemo, demo, family_labels, known_likelihoods, load_paths,
    make_fold_splits, posterior, prepare_stimuli, read_recording, save_results, score_choices,
)


def run(fold,root,images,split,entries):
    ids = split.seen_targets
    n = len(ids)
    assert (len(split.unseen_targets), n, 3*n) == (340,2408,7224)
    ink = images[ids].reshape(n,16,4,16,4).mean((2,4)).reshape(n,-1).astype('f')
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink,axis=1,keepdims=True),1e-8)
    ink = torch.from_numpy(ink*16)
    kernel,_ = prepare_stimuli(images[ids],images[split.unseen_targets])
    utility = np.load(RUNS/'exp40_expected_utility'/f'utility_f{fold}.npy')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{fold}.npz') as z:
        utility = corrected_utility(utility,dict(z))
    memo = ExactPairOCFMemo(RUNS/'exp77_independent_decoders'/f'pairs_f{fold}.npz')
    memo.path = OUT/f't3pairs{fold}.npz'
    families,_ = family_labels(images[ids],images[ids])
    scores, identities, decisions, top100 = [], [], [], []
    for m,mouse in enumerate(('mice1','mice2')):
        raw = [read_recording(root,next(e for e in entries if e['split']=='train' and
               (e['mouse'],e['session'])==(mouse,day)))[0][ids] for day in split.train_sessions]
        train = [x[:,:3] for x in raw]
        queries = [x[:,3:4] for x in raw]
        seed = 691+2*fold+m
        model = ranker(train,kernel,ink,seed+1000)
        net,_ = train_model(train,kernel,ink,seed)
        with np.load(CONTROL/f'f{fold}_{mouse}.npz') as z:
            old = z['pred'].reshape(3,n)
            oldscore = z['score'].reshape(3,n)
        for j,(q,g,base) in enumerate(episodes(train,queries,kernel)):
            with torch.no_grad():
                other = posterior(net(q,g,ink).numpy(),.36)
            incumbent,_ = rescore(model,base,other,q.numpy(),g.numpy())
            outputs = [incumbent]
            for s in known_likelihoods(train,queries[j],families,session=j):
                alt = posterior(s,.36)
                outputs.append(softmax(.85*np.log(np.maximum(incumbent,1e-30)) +
                                       .15*np.log(np.maximum(alt,1e-30)),axis=1))
            choices = [(p @ utility.T).argmax(1) for p in outputs]
            np.testing.assert_array_equal(ids[choices[0]],old[j])
            vals,_ = score_choices([ids[c] for c in choices],ids,images,memo)
            np.testing.assert_array_equal(vals[0],oldscore[j])
            scores.append(vals)
            decisions.append(choices)
            identities.append([p.argmax(1) for p in outputs])
            top100.append([(np.argpartition(p,-100,axis=1)[:,-100:]==np.arange(n)[:,None]).any(1) for p in outputs])
        print('verified Task 3',fold,mouse,flush=True)
    save_results('t3',fold,ids,families,scores,identities,decisions,top100)


if __name__=='__main__':
    torch.set_num_threads(4)
    demo()
    root = load_paths().official
    images = np.load(root/'train/pictures.npz')['images']
    entries = json.loads((root/'catalog.json').read_text())['blocks']
    for f,split in enumerate(make_fold_splits(images,seed=0)[:2]):
        run(f,root,np.uint8(images>=128)*255,split,entries)
