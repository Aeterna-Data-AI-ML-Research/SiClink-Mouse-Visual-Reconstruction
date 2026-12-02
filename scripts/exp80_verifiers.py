"""Balanced binary classifiers for each known glyph against different kinds of negatives."""
import json
from itertools import combinations

import numpy as np
import torch

from scripts.exp76_match import train_matcher, embed
from scripts.exp80_glyph_experts import (
    OUT, family_labels, load_paths, make_fold_splits, neural_features, run_task2,
)


def competitors(kernel, families):
    n = len(families)
    k = min(32,n-1)
    rng = np.random.default_rng(80)
    result = [[],[],[]]
    for i in range(n):
        others = np.flatnonzero(np.arange(n)!=i)
        relatives = others[families[others]==families[i]]
        if not len(relatives):
            relatives = others
        result[0].append(rng.choice(others,k,replace=False))
        result[1].append(rng.choice(relatives,k,replace=len(relatives)<k))
        nearest = others[np.argsort(-kernel[i,others],kind='stable')[:k]]
        result[2].append(nearest)
    return [np.array(a) for a in result]


def logistic_scores(observations, query, rivals):
    source = torch.from_numpy(observations) * np.sqrt(observations.shape[-1])
    target = torch.from_numpy(query) * np.sqrt(query.shape[-1])
    scores = []
    for start in range(0,len(source),64):
        pos = source[start:start+64]
        neg = source[rivals[start:start+64]].flatten(1,2)
        weights = torch.zeros(len(pos),pos.shape[2],1)
        bias = torch.zeros(len(pos),1,1)
        for _ in range(25):
            dp = torch.sigmoid(pos @ weights + bias) - 1
            dn = torch.sigmoid(neg @ weights + bias)
            grad = .5*(pos.transpose(1,2) @ dp / pos.shape[1] + neg.transpose(1,2) @ dn / neg.shape[1])
            weights -= .12*(grad+.5*weights)
            bias -= .06*(dp.mean(1,keepdim=True)+dn.mean(1,keepdim=True))
        scores.append(target @ weights[:,:,0].T + bias[:,0,0])
    return torch.cat(scores,dim=1).numpy()


def verifier_signals(train, query, pictures, families, kernel, seed):
    sources = [neural_features(x) for x in train]
    net,stats = train_matcher(sources,pictures,seed)
    samples = []
    for x, stat in zip(sources,stats):
        samples.append(embed(net,x,*stat))
        for pair in combinations(range(x.shape[1]),2):
            samples.append(embed(net,x[:,pair],*stat))
    features = neural_features(query)
    test = embed(net,features,features.mean((0,1)),np.maximum(features.std((0,1)),.12))
    samples = np.stack(samples,axis=1)
    return [logistic_scores(samples,test,neg) for neg in competitors(kernel['K_tt'],families)]


if __name__=='__main__':
    torch.set_num_threads(4)
    paths = load_paths()
    pixels = np.load(paths.demo/'train/pictures.npz')['images'].astype('f')
    features = pixels.reshape(len(pixels),-1)[:,::128] / 255
    fam,_ = family_labels(pixels,pixels)
    for rivals in competitors(features @ features.T,fam):
        assert np.isfinite(logistic_scores(np.repeat(features[:,None],3,axis=1),features,rivals)).all()
    root = paths.official
    raw = np.load(root/'train/pictures.npz')['images']
    entries = json.loads((root/'catalog.json').read_text())['blocks']
    for f,split in enumerate(make_fold_splits(raw,seed=0)):
        run_task2(f,root,np.uint8(raw>=128)*255,split,entries,verifier=verifier_signals)
