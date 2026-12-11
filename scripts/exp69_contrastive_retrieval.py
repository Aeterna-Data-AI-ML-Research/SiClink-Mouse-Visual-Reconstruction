"""Repeat-episodic neural retrieval with decoder-mined negatives."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import softmax
from scripts.exp66_visual_retrieval import neural_features
from scripts.exp63_task3_retrieval import (
    RUNS, load_paths, make_fold_splits, prepare_stimuli, corrected_utility,
    ExactPairOCFMemo, read_recording, time_bank, time_components, view,
    score_time, add_evidence, posterior, top, eval_ocf_closed_bank,
    paired_sample_bootstrap_z,
)

OUT = RUNS / 'exp69_contrastive_retrieval'


class Retriever(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Dropout(.15),nn.Linear(width,640),
                                     nn.LayerNorm(640),nn.GELU(),nn.Dropout(.25),
                                     nn.Linear(640,160))
        self.visual = nn.Linear(256,160,bias=False)

    def forward(self,q,g,ink):
        query = F.normalize(self.encoder(q))
        templates = F.normalize(self.encoder(g) + self.visual(ink))
        return 12 * query @ templates.T


def episodes(train,queries,kernel,features_fn=neural_features):
    features = [features_fn(x) for x in train]
    means = [x.mean((0,1)) for x in features]
    scales = [np.maximum(.12,x.std((0,1))) for x in features]
    templates = [(x.mean(1)-m)/s for x,m,s in zip(features,means,scales)]
    shared = np.mean(templates,axis=0)
    profiles = [x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
    fit,days = zip(*(time_bank(x,p) for x,p in zip(train,profiles)))
    filters = time_components(days,'t3')
    for j,trial in enumerate(queries):
        q,y = time_bank(trial,profiles[j])
        base = posterior(add_evidence(view(fit,q,kernel,j)[2],
                         score_time(days,filters,y,kernel,j),.35),.36)
        obs = (features_fn(trial)[:,0]-means[j])/scales[j]
        yield torch.from_numpy(obs),torch.from_numpy(.5*templates[j]+.5*shared),base


def train_model(train,kernel,ink,seed,features_fn=neural_features,*,epochs=6,on_epoch=None):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    bank = []
    for hold in range(train[0].shape[1]):
        source = [np.delete(x,hold,axis=1) for x in train]
        queries = [x[:,hold:hold+1] for x in train]
        for q,g,base in episodes(source,queries,kernel,features_fn):
            ids = np.arange(len(q))
            shortlist = top(base,200)
            missed = ~(shortlist==ids[:,None]).any(1)
            hard = top(base,12)
            bank.append((q,g,missed,hard))
    return fit_bank(bank,ink,rng,epochs=epochs,on_epoch=on_epoch)


def fit_bank(bank,ink,rng,*,epochs=6,on_epoch=None):
    net = Retriever(bank[0][0].shape[1])
    params = sum(p.numel() for p in net.parameters())
    assert params>=300000
    opt = torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.02)
    losses = []
    for epoch in range(epochs):
        total = count = 0
        for e in rng.permutation(len(bank)):
            q,g,missed,hard = bank[e]
            for batch in np.array_split(rng.permutation(len(q)),10):
                distractors = hard[batch,rng.integers(12,size=len(batch))]
                gallery = np.unique(np.concatenate([batch,distractors]))
                truth = torch.from_numpy(np.searchsorted(gallery,batch))
                logits = net(q[batch],g[gallery],ink[gallery])
                weight = torch.from_numpy((1.+missed[batch]).astype('f'))
                loss = (weight*F.cross_entropy(logits,truth,reduction='none')).sum()/weight.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()*len(batch)
                count += len(batch)
        losses.append(total/count)
        if on_epoch is not None:
            on_epoch(epoch+1,net,losses[-1])
    print('parameters',params,'epoch losses',losses,flush=True)
    return net.eval(),losses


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
    ink = torch.from_numpy(ink*16)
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
        seed = 690+f*2+int(mouse[-1])
        net,losses = train_model(train,kernel,ink,seed)
        records = []
        for q,g,base in episodes(train,[x[:,3:4] for x in raw],kernel):
            with torch.no_grad():
                other = posterior(net(q,g,ink).numpy(),.36)
            # Weighted geometric pooling. The whole bank remains eligible.
            mixed = softmax(.85*np.log(np.maximum(base,1e-30))+
                            .15*np.log(np.maximum(other,1e-30)),axis=1)
            control = ids[np.argmax(base @ utility.T,axis=1)]
            pred = ids[np.argmax(mixed @ utility.T,axis=1)]
            def hit(p,k):
                return (top(p,k)==np.arange(n)[:,None]).any(1)
            old,new,inside = hit(base,100),hit(mixed,100),hit(base,200)
            records.append((pred,control,new,old,~inside & new,
                            ~inside & hit(other,200),hit(other,100)))
        pred,control,new,old,recovered,nominated,standalone = map(np.concatenate,zip(*records))
        with np.load(RUNS/'exp50_reliable_time'/f't3_0.35_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(control,z['pred'])
            truth,baseline = z['truth'],z['scores']
        np.testing.assert_array_equal(truth,np.tile(ids,3))
        scores = eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=6)
        assert len(scores)==7224
        vectors.append((scores,baseline,new,old,recovered,nominated,standalone))
        np.savez_compressed(OUT/f'f{f}_{mouse}.npz',scores=scores,baseline=baseline,
                            new=new,old=old,recovered=recovered,nominated=nominated,
                            standalone=standalone,pred=pred,truth=truth,losses=losses)
        print(f,mouse,flush=True)
    score,base,new,old,recovered,nominated,standalone = np.concatenate(vectors,axis=1)
    report = dict(recovered=int(recovered.sum()),nominated=int(nominated.sum()),
                  standalone=float(standalone.mean()),gained=int((new>old).sum()),lost=int((new<old).sum()))
    for name,a,b in [('recall',100*new,100*old),('ocf',score,base)]:
        report[name] = dict(base=float(b.mean()),candidate=float(a.mean()),
            **paired_sample_bootstrap_z(a.reshape(6,n).mean(0),b.reshape(6,n).mean(0),seed=69+f))
    (OUT/f'f{f}.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    torch.set_num_threads(4)
    torch.manual_seed(69)
    demo = load_block(load_paths().demo/'train/mice1/session1.npz',134,[(i,i+1) for i in range(25)])
    sample = np.resize(demo['X'],(240,4,134,25))
    z = torch.from_numpy(neural_features(sample))
    net = Retriever(z.shape[-1])
    loss = F.cross_entropy(net(z[:,3],z[:,:3].mean(1),torch.zeros(240,256)),torch.arange(240))
    loss.backward()
    assert loss.isfinite()
    for fold in (0,1):
        run(fold)
